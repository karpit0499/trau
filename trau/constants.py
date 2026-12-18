"""Fixed constants of Trau 1.0. They are not parameters."""

# ---- the model's requests
MODEL_SEED = 1                 # seed of every request at temperature 0
MAX_TOKENS = 3000              # longest answer of the model, every step
MAX_TOKENS_AFTER_CUT = 6000    # the mark reader's question again, when its answer was cut off at MAX_TOKENS
DRAFT_TEMPERATURE = 0.7        # temperature of a sampled answer (second try after an answer that cannot be read)
DRAFT_TOP_P = 0.95
RETRY_SEED = 7                 # seed of the second try after an answer that cannot be read
TRIES = 3                      # tries of one request when the server fails or the answer cannot be read
JSON_FORMAT = {'type': 'object'}   # the `format` field of a request whose answer must be any JSON object: a JSON schema.
#                                    With the plain value "json", Ollama lets the model write white space without end and then stops the request.
MARKS_SCHEMA = {'type': 'object', 'additionalProperties': False, 'required': ['marks'], 'properties': {'marks': {'type': 'array', 'items': {
    'type': 'object', 'additionalProperties': False, 'required': ['row_id', 'column', 'correct'],
    'properties': {'row_id': {'type': 'integer'}, 'column': {'type': 'string'}, 'correct': {'type': 'string'},
                   'because': {'type': 'array', 'items': {'type': 'string'}}}}}}}
#                                    the `format` field of the mark reader's follow-up (cases "answer not readable" and "list ended early"):
#                                    the server writes the answer in this form, so that it can always be read
CONTEXT_TOKENS = 16384         # context of one request (prompt and answer) at the model server
SAMPLED_TOP_K = 40             # a sampled answer: top_k and min_p
SAMPLED_MIN_P = 0.05

# ---- values that count as "no value"
NULLS = {'', 'nan', 'null', 'none', 'n/a', 'na', '-', '--', '?'}

# ---- Plan
PLAN_SAMPLE_ROWS = 20          # rows shown to the model with the column profile
PROFILE_TOP_VALUES = 8         # most frequent values per column in the profile
PROFILE_RARE_VALUES = 5        # values that occur once, per column, in the profile
TIME_LIMIT_SECONDS = 20        # default of the parameter TIME_LIMIT

# ---- Generalize: rules
MAX_RULES = 5                  # rules the rule writer may give in one answer
CATCH_ALL_SHARE = 0.5          # a rule (or a value) that covers more than this share of a column is a catch-all
GROUP_MIN_ROWS = 3             # a group of rows with the same key counts from this size

# ---- Generalize: detectors
TYPO_MAX_DISTANCE = 2          # characters that may differ (1 for a value of up to 5 characters)
TYPO_MIN_COUNT = 5             # rows of the frequent value
TYPO_MIN_RATIO = 10            # the frequent value has at least this many times the rows of the rare value
