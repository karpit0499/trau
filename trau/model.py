"""The connection to the model server (Ollama), and the stored answers.

A request is one system message and one user message. Every answer is stored in a folder (one file per request, named by the SHA-256 of
the request), so that a run can be repeated from the stored answers without a model ("replay")."""
import hashlib
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request

from . import constants as K

_BAD_ESCAPE = re.compile(r'\\(?:["\\/bfnrtu]|$)|\\')


def repair_escapes(text):
    """Double the backslashes that JSON does not allow (for example \\d in a pattern). Valid escapes stay as they are."""
    return _BAD_ESCAPE.sub(lambda m: m.group(0) if len(m.group(0)) > 1 else '\\\\', text)


def _json_at(text, start):
    """The JSON object that starts at text[start] (or None) and the position after it."""
    depth, in_string, escaped = 0, False, False
    for k in range(start, len(text)):
        ch = text[k]
        if in_string:
            if escaped:
                escaped = False
            elif ch == '\\':
                escaped = True
            elif ch == '"':
                in_string = False
        elif ch == '"':
            in_string = True
        elif ch == '{':
            depth += 1
        elif ch == '}':
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(text[start:k + 1]), k + 1
                except ValueError:
                    return None, k + 1
    return None, len(text)


def read_json(text, check):
    """The last JSON object in the text that passes check (a model may write drafts before its answer)."""
    found, s = [], text.find('{')
    while s != -1:
        obj, end = _json_at(text, s)
        if obj is not None:
            found.append(obj)
            s = text.find('{', end)
        else:
            s = text.find('{', s + 1)
    for obj in reversed(found):
        if isinstance(obj, dict) and check(obj):
            return obj
    return None


# ----------------------------------------------------------------------------------------------------------------- the Ollama server
def post_json(url, body, timeout=60):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
    return json.loads(urllib.request.urlopen(req, timeout=timeout).read())


def get_json(url, timeout=10):
    return json.loads(urllib.request.urlopen(url, timeout=timeout).read())


def same_model(a, b):
    """Two model names at the server are the same model ("llama3" and "llama3:latest" are)."""
    full = lambda x: x if ':' in x.split('/')[-1] else x + ':latest'          # noqa: E731
    return full(a) == full(b)


def server_models(host):
    """The names of the models pulled at the Ollama server, or None when the server cannot be reached."""
    try:
        return sorted(m['name'] for m in get_json(host.rstrip('/') + '/api/tags').get('models', []))
    except Exception:
        return None


def unload_others(host, keep):
    """Unloads every model that the server holds in memory except `keep` (keep_alive 0), so that one model at a time is in memory."""
    try:
        loaded = [m['name'] for m in get_json(host.rstrip('/') + '/api/ps').get('models', [])]
    except Exception:
        return
    for name in loaded:
        if not same_model(name, keep):
            try:
                post_json(host.rstrip('/') + '/api/generate', {'model': name, 'keep_alive': 0}, timeout=120)
            except Exception:
                pass


def check_model(host, name):
    """(ok, text): is the Ollama server reachable at host, and is the model `name` pulled there?"""
    names = server_models(host)
    if names is None:
        return False, 'No Ollama server answers at %s. Start Ollama (the app, or "ollama serve") and run this cell again.' % host
    if not any(same_model(n, name) for n in names):
        return False, 'The model "%s" is not pulled at %s. Pull it with: ollama pull %s\nModels there: %s' % (name, host, name, ', '.join(names) or 'none')
    return True, 'Ollama answers at %s and has the model "%s".' % (host, name)


class NoStoredAnswer(Exception):
    """A replay needs a request that is not in the stored answers."""


class Model:
    """Asks the model and stores its answers.

    host            address of the Ollama server; None = replay: every answer comes from the stored answers
    name            the model's tag at the server
    stored_answers  folder of the stored answers; None = nothing is read or stored
    save            store new answers (parameter SAVE_RESULTS)
    temperature     temperature of an answer that is not a sampled draft (parameter TEMPERATURE)
    max_tokens      longest answer (parameter MAX_TOKENS, "answer")
    run             name of the run, for example "10_27" (tuples, seed). See "Stored answers" below.
    exclusive       before each request, the server's other loaded models are unloaded (for a computer with little memory)

    Stored answers. A readable answer is stored once, in <stored_answers>/<first 2 characters of the key>/<key>.json, and is never asked
    for again. A request WITHOUT a readable answer (the model's text could not be read, or the server failed) is not stored: the next
    run asks again. So that a replay still takes the path of the run, the requests that a run could not read are written to
    <stored_answers>/runs/<run>.json at the end of the run (save_run), and a replay of that run reads them first."""

    def __init__(self, host=None, name='', stored_answers=None, save=True, temperature=0, max_tokens=K.MAX_TOKENS, run=None, timeout=1800,
                 exclusive=False):
        self.host, self.name, self.folder, self.save, self.timeout = host.rstrip('/') if host else host, name, stored_answers, save, timeout
        self.exclusive = exclusive              # unload the server's other models before each request (one model in memory at a time)
        self.temperature, self.max_tokens, self.run = temperature, max_tokens, run
        self.lock = threading.Lock()
        self.asked = []                       # keys of all requests of this object, in the order they were made
        self.sent = 0                         # requests that went to the server
        self.failed = {}                      # this run's requests without a readable answer: key -> what is known (token counts, error text)
        self.at_context_limit = 0             # requests whose prompt filled the context (must stay 0: a run with such a request is not valid)
        self._failed_in_run = {}              # replay: the requests that the run could not read
        if not host and self._run_path() and os.path.exists(self._run_path()):
            with open(self._run_path()) as f:
                self._failed_in_run = json.load(f)['failed']

    @property
    def not_readable(self):
        return sum('error' not in v for v in self.failed.values())

    @property
    def errors(self):
        return sum('error' in v for v in self.failed.values())

    # ---- one request and its key
    def request(self, system, user, seed, sampled=False, max_tokens=None, json_format=False):
        """The request in the form of Ollama's /api/chat. `truncate` and `shift` are off: a prompt that does not fit the context gives
        an error, never a cut prompt. `think` is off: the model answers without a thinking part."""
        messages = ([{'role': 'system', 'content': system}] if system is not None else []) + [{'role': 'user', 'content': user}]
        options = {'seed': seed, 'temperature': K.DRAFT_TEMPERATURE if sampled else self.temperature,
                   'num_predict': self.max_tokens if max_tokens is None else max_tokens, 'num_ctx': K.CONTEXT_TOKENS}
        if options['temperature']:
            options.update(top_p=K.DRAFT_TOP_P, top_k=K.SAMPLED_TOP_K, min_p=K.SAMPLED_MIN_P)
        request = {'model': self.name, 'messages': messages, 'stream': False, 'think': False, 'truncate': False, 'shift': False, 'keep_alive': -1,
                   'options': options}
        if json_format:                                   # True: any JSON object (K.JSON_FORMAT); a dict: that JSON schema
            request['format'] = K.JSON_FORMAT if json_format is True else json_format
        return request

    @staticmethod
    def key(request):
        return hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()

    def _path(self, key):
        return os.path.join(self.folder, key[:2], key + '.json') if self.folder else None

    def _run_path(self):
        return os.path.join(self.folder, 'runs', self.run + '.json') if self.folder and self.run else None

    def _stored(self, key):
        p = self._path(key)
        if p and os.path.exists(p):
            with open(p) as f:
                return json.load(f)
        return None

    def _store(self, key, record):
        if not (self.folder and self.save):
            return
        p = self._path(key)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        tmp = p + '.tmp%d' % threading.get_ident()
        with open(tmp, 'w') as f:
            json.dump(record, f)
        os.replace(tmp, p)

    def save_run(self):
        """At the end of a run with a server: writes down the requests that this run could not read (or removes an older list)."""
        p = self._run_path()
        if not (p and self.save and self.host):
            return
        if self.failed:
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p + '.tmp', 'w') as f:
                json.dump({'run': self.run, 'failed': self.failed}, f)
            os.replace(p + '.tmp', p)
        elif os.path.exists(p):
            os.remove(p)

    def _fail(self, key, what):
        with self.lock:
            self.failed[key] = what

    def _send(self, request):
        """(text, prompt tokens, answer tokens, answer ended at a length limit). The request is sent as it is keyed, with two exceptions
        that do not change the answer: with exclusive, the server's other models are unloaded first; a server that does not accept the
        field `think` for this model gets the request without it."""
        if not self.host:
            raise NoStoredAnswer('this request is not in the stored answers, and no model server is set')
        if self.exclusive:
            unload_others(self.host, request['model'])
        try:
            rep = post_json(self.host + '/api/chat', request, self.timeout)
        except urllib.error.HTTPError as e:              # keep the server's own error text
            text = e.read().decode('utf-8', 'replace')[:300]
            if e.code == 400 and 'think' in text.lower() and 'think' in request:
                rep = post_json(self.host + '/api/chat', {k: v for k, v in request.items() if k != 'think'}, self.timeout)
            else:
                raise RuntimeError('HTTP %d from the model server: %s' % (e.code, text[:200])) from None
        prompt_tokens, answer_tokens = rep.get('prompt_eval_count', 0), rep.get('eval_count', 0)
        with self.lock:
            self.sent += 1
            self.at_context_limit += prompt_tokens >= K.CONTEXT_TOKENS - 1
        return (rep.get('message') or {}).get('content') or '', prompt_tokens, answer_tokens, rep.get('done_reason') == 'length'

    # ---- asking
    def ask(self, system, user, check, seed=K.MODEL_SEED, sampled=False, max_tokens=None, json_format=False):
        """One answer as a JSON object that passes check, or None. Returns (answer, info); info['error'] marks a server problem,
        info['cut_off'] an answer that reached the length limit. json_format: a JSON schema that the server holds the answer to."""
        return self._ask(system, user, check, seed, sampled, recheck=False, repair=True, max_tokens=max_tokens, json_format=json_format)

    def _ask(self, system, user, check, seed, sampled, recheck, repair, max_tokens=None, json_format=False):
        request = self.request(system, user, seed, sampled, max_tokens, json_format)
        limit = request['options']['num_predict']
        key = self.key(request)
        with self.lock:
            self.asked.append(key)
        if key in self._failed_in_run:                    # replay: the run had no readable answer to this request
            self._fail(key, self._failed_in_run[key])
            return None, self._failed_in_run[key]
        rec = self._stored(key)
        if rec is not None and (not recheck or (isinstance(rec.get('answer'), dict) and check(rec['answer']))):
            return rec['answer'], rec.get('info', {})
        answer, info = None, {}
        for attempt in range(K.TRIES):
            try:
                text, prompt_tokens, answer_tokens, at_limit = self._send(dict(request, options=dict(request['options'], seed=seed + attempt)))
                info = {'prompt_tokens': prompt_tokens, 'completion_tokens': answer_tokens, 'attempt': attempt, 'content_chars': len(text)}
                got = read_json(text, check)
                if got is None and repair:
                    fixed = repair_escapes(text)
                    if fixed != text:
                        got = read_json(fixed, check)
                        if got is not None:
                            info['repaired'] = True
                if got is not None:
                    answer = got
                    break
                info['cut_off'] = at_limit or answer_tokens >= limit
                if info['cut_off']:                       # the same request would be cut off again
                    break
            except NoStoredAnswer:
                raise
            except Exception as e:                        # server or network error: try again
                info = {'error': repr(e)[:300]}
                time.sleep(5)
        if answer is not None:
            self._store(key, {'request': request, 'answer': answer, 'info': info})
        else:
            self._fail(key, info)
        return answer, info
