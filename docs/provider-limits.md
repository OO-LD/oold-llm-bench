# Grammar limits by provider

Measured 2026-10-13 against the live endpoints this benchmark uses. Every number
below comes from a request that was actually sent. A limit is the largest value
the provider accepted; the first value above it was refused at request time,
before any token was generated. That refusal is a 400 everywhere except where
the text says otherwise.

Method: one probe per request, prompt `Answer.`, `max_tokens` 64, binary search
with an exponential bracket, 0.3 s between calls. The schema was sent as a
grammar through `with_structured_output(..., include_raw=True)`, with
`method="json_schema"` on the Anthropic transport and `strict=True` on the
OpenAI transport. On Anthropic the LangChain default `method="function_calling"`
applies no grammar at all, so it was not used. Enforcement was verified per
model with a one-value enum the answer could not satisfy otherwise: every model
in the table returned the enum value, so the grammar was live.

Nesting is counted in object levels, the way the OpenAI error message counts it:
a root object holding a string is one level.

The vLLM and open-weight hosts were measured in a second round on the same day,
after the corpus duration pattern lost its lookahead and the 9B came back with a
larger context. They are slower, so `max_tokens` was 16 there and a request that
did not answer inside the timeout was recorded as a failure and not retried.

These are the limits of the deployments this repository is configured against,
not of the providers in the abstract. Five of the six models answer behind a
hosted gateway, and one of the limits below belongs to that gateway rather than
to any model.

## Summary by grammar backend

Three grammar engines were measured. Where a backend hosts more than one model
the tighter number is given, because that is the one a condition has to fit.

| limit | Anthropic | OpenAI | vLLM (qwen3.5-9b) |
|---|---|---|---|
| required properties in one object | 72 | 5,000 | 16,665 |
| optional properties in one object | 16 | 5,000 | 16,665 |
| values in one string enum | no grammar limit | 1,000 | 49,993 |
| enum values summed over 10 properties | no grammar limit | 1,000 | 49,950 |
| object nesting levels | 30 (gateway) | 10 | 61 |
| `anyOf` arms in one position | 47 | 4,999 | 1,999, see below |
| `$defs`, each referenced once | 28 | 5,000 | 7,142 |
| lookahead, lookbehind, backreference in a `pattern` | not measured | not measured | refused, with a reason |

Read across the row rather than down the column: the three engines are tight in
different places. Anthropic is tight on structure and has no enum ceiling worth
reaching, OpenAI is the mirror of that, and vLLM is more permissive than either
except on `anyOf`, where it refuses at exactly 2,000 arms.

Two numbers carry most of the consequence for this benchmark. Anthropic's 16
optional properties is the lowest ceiling measured anywhere and is more than
four times tighter than its own required-property ceiling, so a schema pays for
leaving a slot optional. OpenAI's 1,000 enum values is summed across the whole
schema rather than per enum, so ten properties of a hundred values each reach
it too.

## Which step reaches a limit

What each step of the pipeline sends for one recipe page, measured from the
requests themselves rather than estimated.

| step | widest object | enum values | `anyOf` arms | `$defs` | bytes |
|---|---|---|---|---|---|
| identify | 2 | 61 | 0 | 0 | 1,643 |
| fillable, one call per class | 20 | 133 | 0 | 1 | 2,796 |
| extract | 27 | 135 | 3 | 23 | 26,291 |
| single shot | 142 | 1,288 | 61 | 0 | 919,734 |

Identify reaches nothing on any backend and never has.

Fillable reaches nothing now. It used to send 1,049 enum values in one
request, over OpenAI's cap of 1,000, which is the `Expected at most 1000 enum
values` that made the strict arm unrunnable there; sharing one enumeration per
class rather than writing one per entity removed it. It also used to be
refused by Anthropic as too complex, which the one-call-per-class split
removed.

Extract is the only step of the chain still near a limit: 23 definitions
against Anthropic's 28, and a 26 KB grammar, which is what the vLLM host does
not answer under. It is also the step that needs the split and retry, since 19
keys was refused where 18 compiled.

Single shot is outside every hosted backend at once, which is why it does not
run: 142 properties in one object against Anthropic's 73 required and 24
optional against its 16, 1,288 enum values against OpenAI's 1,000, 61 `anyOf`
arms against Anthropic's 47, and 919,734 bytes that two of the three hosts
bill to the context window. It is not one limit to raise, it is four.

## What was re-checked

Two vLLM numbers were measured a second time, independently of the run that
produced the table.

The property ceiling reproduces exactly. 16,665 required boolean properties, a
661,138 byte schema, answered in 5.3 seconds; 16,666 was refused in 0.4 seconds
with `Grammar error: schema too large`. Same boundary, same text.

The `anyOf` figure does not. 1,999 arms is recorded as accepted and on the
re-check it returned nothing in 600 seconds, at a schema of 74,968 bytes. The
reading that fits both runs is that the grammar compiled and the request never
answered, which is the distinction the next section is about. Treat 1,999 as a
compile ceiling and not as a number any condition can use.

## Accepting a grammar is not answering under it

The numbers above say what each backend compiles. On vLLM that is a long way
from what it answers in a usable time, and the gap is the practical limit.

Timed per call through the multi-step pipeline on qwen3.5-9b, one recipe page:

| call | grammar | prompt | time |
|---|---|---|---|
| identify | 1,643 B | 95,524 chars | 29.3 s |
| fillable | 2,128 B | 36,318 chars | 1.6 s |
| fillable | 2,240 B | 69,791 chars | 14.0 s |
| fillable | 2,802 B | 53,734 chars | 47.2 s |
| extract | 29,641 B | 76,041 chars | no answer in 600 s |

Prompt size is not the cost: the same host ingests 30,020 tokens in 5.1 s, at
5,899 input tokens per second, which is the same order as gpt-oss-120b. Every
grammar under 3 KB answers. The one at 29.6 KB does not come back, against a
measured structural ceiling of 16,665 properties, so a schema this host accepts
by the table is one it cannot be used with.

Two shapes of the same effect were seen elsewhere. gpt-oss-120b took 182 s to
fill one unconstrained string where a closed enum took 1.2 s, and qwen3.5-9b
returns `finish_reason: length` with `content: null` when a grammar leaves the
model room, spending the whole completion budget on a value a one-string enum
pins exactly.

So a condition that runs on a hosted provider can be unrunnable on a local one
at a schema size well inside what that host reports as acceptable, and the
failure arrives as a timeout rather than as a refusal, which no split-and-retry
triggers on.

## Backends with no result

Neither of these produced a measurement, and neither is a finding about a
model.

`phi-4` refuses a schema outright: `Response format was json_schema but must be
either 'text' or 'json_object'`, on the first request. It can be asked for JSON
and never for a shape, so it cannot take part in an enforced condition at all.
Nothing was searched.

`qwen3.5-4b` and `qwen3.8-27b` were not reachable: `VLLM_4B_ENDPOINT` and
`VLLM_27B_ENDPOINT` are absent from this checkout, while `VLLM_API_KEY` and
`VLLM_9B_ENDPOINT` are present. That is a missing deployment, not a limit.

## What each provider accepts

| limit | claude-haiku-4-5 | claude-sonnet-5 | gpt-5-mini | gpt-5-nano | llama-3.3-70b-instruct | mistral-small-2603 | qwen3.5-9b | gpt-oss-120b | deepseek-v3.2 |
|---|---|---|---|---|---|---|---|---|---|
| required properties in one object | **73** | **72** | **5,000** | **5,000** | 14,000+ | 12,922 (c) | **16,665** | **32,768** (s) | 72,704+ (t) |
| optional properties in one object | **16** | **16** | **5,000** | **5,000** | 8,192+ | 8,192+ | **16,665** | **32,768** (s) | 65,536+ |
| values in one string enum | 28,688 (c) | 65,536+ | **1,000** | **1,000** | 40,000+ | 34,147 (c) | **49,993** | 131,072+ (t) | 131,072+ |
| enum values over 10 properties | 16,380+ | 16,380+ | **1,000** | **1,000** | 20,000+ | 10,240+ | **49,950** | 131,070+ | 131,070+ |
| object nesting levels | 30 (g) | 30 (g) | **10** | **10** | 30 (g) | **119** (e) | **61** | 30 (g) | 30 (g) |
| `anyOf` arms in one position | **48** | **47** | **4,999** | not run | 4,783 (c) | 4,096+ | **1,999** (e) | **32,766** (s) | 24,574+ (t) |
| `$defs`, each referenced once | **29** | **28** | **5,000** | not run | 3,499 (c) | 3,072+ | **7,142** | **10,001** (s) | 29,696+ (t) |
| schema bytes, padded descriptions | 200,025 (c) | 999,929 (c) | 458,537 (i) | 544,161 (c) | 524,097 (c) | 260,089 (c) | 67,108,857+ | 4,194,297+ | 4,194,297+ |

Bold is a limit of the grammar compiler. The other marks say the request died of
something else: **(c)** context window, **(g)** gateway JSON parser,
**(i)** an unexplained internal error, **(t)** no answer before the client gave
up. **(e)** is a compiler limit that arrives as a 500 rather than a 400, and
**(s)** one that arrives as an HTTP 200 carrying no completion at all. A
trailing **+** means no failure was found and the number is where the search
stopped, not a ceiling.

Two models in the catalogue produced no row. `phi-4` refuses a schema outright,
and `qwen3.5-4b` has no endpoint configured. Both are covered below.

Two shapes that separate a count limit from a size limit:

| probe | claude-haiku-4-5 | claude-sonnet-5 | gpt-5-mini | llama-3.3-70b-instruct |
|---|---|---|---|---|
| required properties, names `p0..pN` | 73 at 2,628 bytes | 72 at 2,593 bytes | 5,000 at 192,873 bytes | 14,000+ |
| required properties, 31-char names | 73 at 6,736 bytes | 72 at 6,645 bytes | 3,870 at 352,263 bytes | 6,022 (c) |

Anthropic counts properties and nothing else. The same 73 holds for
`{"type": "boolean"}`, `{"type": "string"}`, `{"type": "integer"}` and for a
string property carrying a description, across a 2.6x spread in bytes. OpenAI
counts both, under two separate budgets that bite at different times.

## Anthropic

Both Claude models were reached on the Anthropic transport. They behave
identically in kind and differ by one property in degree.

Property count, `anyOf` arms and `$defs` all end in the same error:

```
Error code: 400 - {'type': 'error', 'error': {'type': 'invalid_request_error',
'message': 'The compiled grammar is too large, which would cause performance
issues. Simplify your tool schemas or reduce the number of strict tools.'}}
```

Optional properties end in a different one, and far sooner:

```
Error code: 400 - {'type': 'error', 'error': {'type': 'invalid_request_error',
'message': 'Schema is too complex.'}}
```

The optional ceiling is on optional properties alone. 50 required plus 16
optional is accepted, 16 required plus 16 optional is accepted, 72 required plus
1 optional is accepted, and 0 required plus 17 optional is rejected. The
required count does not move it. 16 optional keys is 65,536 subsets and 17 is
131,072, which would be the number of present-key combinations a compiler has to
enumerate. That is a guess at the mechanism; the measurement is the ceiling.

Depth is not an Anthropic limit. The request at 31 levels never reaches the
grammar compiler:

```
Error code: 400 - {'error': {'code': 'invalid_request', 'message': 'Invalid
request. Error => Request body could not be parsed as JSON.', 'details':
'Invalid request. Error => Request body could not be parsed as JSON.'}}
```

That error does not have the shape of the two above, and it arrives at the same
depth, and with the same cause, as on the OpenAI-transport deployment on the
same resource, which names the mechanism: a JSON reader with a maximum depth of
64. Two JSON levels per schema level puts the wall at 31. Anthropic's own depth
limit, whatever it is, is hidden behind this one.

Enums are not a grammar limit either. Haiku took 28,688 values in a single
string enum and stopped on the context window:

```
Error code: 400 - {'type': 'error', 'error': {'type': 'invalid_request_error',
'message': 'prompt is too long: 200001 tokens > 200000 maximum'}}
```

Sonnet took 65,536 values without complaint, which was the search ceiling, and
on size stopped at its own window:

```
Error code: 400 - {'type': 'error', 'error': {'type': 'invalid_request_error',
'message': 'prompt is too long: 1000499 tokens > 1000000 maximum'}}
```

Two operational notes. Rejections are slow: the 400 for 20 optional properties
took 29 s, so the compiler does the work before it refuses. And some schemas
above the boundary hang instead of failing. 24 optional properties returned
nothing within 45 s, and nothing within 180 s on an earlier attempt, where 17
produced a clean 400.

## OpenAI

`gpt-5-mini` and `gpt-5-nano` returned the same number on every probe both ran,
so the limits belong to the platform, not the model. Each error names its budget.

```
Invalid schema for response_format 'T': 5001 parameters exceeds limit of 5000.
```

```
Invalid schema for response_format 'T': Expected at most 1000 enum values in
total within a single schema when using structured outputs, but received 1001.
Consider reducing the number of enums, or use 'strict: false' to opt out of
structured outputs.
```

```
Invalid schema for response_format 'T': 11 levels of nesting exceeds limit of 10.
```

```
Invalid schema for response_format 'T': Maximum schema size exceeded. Expected
the total schema size (including property names, definition names, enum values,
and const values) to be less than 120000 characters, but your schema has more
than 120001 characters. Consider reducing the length or count of string
literals in your schema, or use strict: false to opt out of structured outputs.
```

Both budgets are per schema, not per position.

- Enums sum. Ten properties of 100 values each pass; ten of 101 fail, and the
  error reports 1,010, the total.
- Properties sum across structure. 4,999 `anyOf` arms of one property each,
  plus the property holding the union, is 5,000 and passes; 5,000 arms fails
  with the parameter error. 5,000 `$defs` referenced once each passes, 5,001
  fails the same way.
- The 120,000 characters count string literals only. Property names of 31
  characters hit it at 3,870 properties, long before the 5,000 cap. Descriptions
  are not counted: a schema padded to 458,537 bytes of description text passed.

Above that, the two deployments fail differently. `gpt-5-nano` runs out of
context:

```
Error code: 400 - {'error': {'message': 'Input tokens exceed the configured
limit of 272000 tokens. Your messages resulted in 272002 tokens. Please reduce
the length of the messages.', 'type': 'invalid_request_error', 'param':
'messages', 'code': 'context_length_exceeded'}}
```

`gpt-5-mini` gives up earlier and says nothing useful:

```
Error code: 400 - {'error': {'message': '{"error": {"message": "The model was
unable to complete inference due to an internal error."}}', 'type':
'invalid_request_error', 'param': 'prompt', 'code': 'invalid_prompt'}}
```

Note the `param` on the nano error: the schema is charged to `messages`. On this
route that is literal. A 75,873-byte schema takes `prompt_tokens` on
`gpt-5-mini` from 46 to 17,030, so a grammar is billed as input even though it
is sent in `response_format`. That is not true of every host; see the token
accounting section.

## llama-3.3-70b-instruct

No grammar limit was found on any count probe. 14,000 required properties,
40,000 enum values in one property and 20,000 spread over ten were all accepted.
Every failure was the context window or the gateway.

```
Error code: 400 - {'error': {'code': 'unsupported_request_value', 'message':
'Model does not support request parameter value supplied: Request context length
(131,073 tokens) exceeds the maximum sequence length for this model (131,072
tokens). Estimated prompt tokens: 131,073, max_tokens: 0. Please reduce the
prompt length or max_tokens value.'}}
```

Depth stops at the same place as on the Claude deployments, and here the
gateway names the mechanism:

```
Error code: 400 - {'error': {'type': 'invalid_request_error', 'message':
"Failed to parse request body as json with error: The reader's MaxDepth of 64
has been exceeded. Path
'response_format.json_schema.schema.properties.a.properties.a.properties.a...
```

## mistral-small-2603

Reached on its own API host rather than the shared gateway, which shows in the
results: no depth wall at 31, and no count limit of any kind. 12,922 required
properties and 34,147 enum values were accepted, and both counts stopped on
context:

```
Error response 400: {"object":"error","message":"Prompt 262148 > 262144 maximum
context length","type":"invalid_request_prompt_too_long","param":null,
"code":"3059","raw_status_code":400}
```

Depth is the one real limit, and it does not come back as a 400. 119 object
levels pass, 120 fails, repeatably after six retries with backoff:

```
Error response 500: {"object":"error","message":"Service unavailable.",
"type":"internal_server_error","param":null,"code":"1000","raw_status_code":500}
```

This host also rate-limits hard and returns 503 under load, both of which look
like a limit if they are not retried:

```
Error response 429: {"object":"error","message":"Rate limit exceeded",
"type":"rate_limited","param":null,"code":"1300","raw_status_code":429}
```

```
Error response 503: {"object":"error","message":"Service unavailable.",
"type":"internal_server_error","param":null,"code":"3800","raw_status_code":503}
```

A first pass without backoff put the depth limit at 65 levels on the strength of
a single 500. With backoff the same request passed, and the boundary moved to
120. Any number measured on this host needs the retry to be real.

## qwen3.5-9b

The only model here that answers on a vLLM host rather than through the shared
gateway, and the only one whose backend says what it is doing. Every count ends
in the same refusal:

```
Error code: 400 - {'error': {'message': 'Grammar error: schema too large',
'type': 'BadRequestError', 'param': None, 'code': 400}}
```

One budget covers the schema, and required and optional properties draw on it
identically: 16,665 either way, at 661,138 bytes required against 505,600
optional. Where Anthropic charges an optional key more than four times what a
required one costs, vLLM charges the same.

The enum budget is summed, as on OpenAI and unlike Anthropic. 49,993 values in
one property, 49,950 over ten, which is the same budget reached two ways.

Depth has its own message and its own mechanism:

```
Error code: 400 - {'error': {'message': 'Grammar error: recursion limit
exceeded at line 1 column 2220', 'type': 'BadRequestError', 'param': None,
'code': 400}}
```

61 object levels pass and 62 do not. This is the only host where the depth
number belongs to the grammar engine rather than to a JSON parser in front of
it, because it is the only one not behind that parser.

`anyOf` breaks differently again, at a suspiciously round number. 1,999 arms
pass; 2,000, repeated twice, and 2,048 return the same thing in under 2 s:

```
Error code: 500 - {'error': {'message': 'Internal server error', 'type':
'InternalServerError', 'param': None, 'code': 500}}
```

Descriptions are free. A schema padded to 67,108,857 bytes was accepted, three
orders of magnitude past anything the counts allow, because padding adds no
grammar.

One operational caveat that does not change the limits but changes what an
acceptance means. On this deployment a request whose grammar leaves the model
room comes back with `finish_reason: length` and `content: null`, having spent
the whole completion budget without emitting anything: 1,200 tokens for a value
the pattern `^abc$` pins to one string. A closed enum answers at once. So an
acceptance here is evidence the grammar compiled, not that an answer came back.

## gpt-oss-120b

Reached on the shared gateway, so it inherits the JSON parser wall at 30 levels
and the error llama gives. Everything else fails in a way no error describes:
HTTP 200, an empty `choices` array, and a `usage` block reporting one prompt
token and one completion token.

```
{"id": "...", "model": "gpt-oss-120b", "choices": [], "usage":
{"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}, "created":
..., "object": "chat.completion"}
```

That is what 32,769 properties returns, and 40,000, where 32,768 answers
normally in 9 s. The same empty body comes back for 32,767 `anyOf` arms and for
10,002 `$defs`. A client that reads `choices[0]` raises `IndexError` and a
runner that catches exceptions records a transport fault, so this failure mode
is easy to misfile as flakiness.

32,768 is 2^15 exactly, and `anyOf` arms draw on the same budget: 32,766 arms
plus the property holding the union lands on the same ceiling. `$defs` has a
separate and lower one at 10,001.

Enums are not constrained anywhere near OpenAI's 1,000. 131,072 values in one
property and 131,070 over ten were both accepted. The next step up stopped
answering inside twelve minutes rather than refusing.

## deepseek-v3.2

No grammar limit was found at all. 72,704 required properties, 65,536 optional,
131,072 enum values in one property and 131,070 across ten, 24,574 `anyOf` arms,
29,696 `$defs` and a 4 MB padded schema were all accepted. The only wall is the
gateway's at 30 levels, and the only other thing that stops a search is latency:
a 2.9 MB schema answers in 46 s, a 4 MB one took 498 s, and above that the
client gives up before the server does. The numbers in the table for this model
are where waiting stopped being worth it, not where the provider said no.

## phi-4, no grammar support

No grammar at any size. The deployment refuses `json_schema` as a response
format outright, on the first request, whatever the schema:

```
Error code: 422 - {'error': {'code': 'Invalid input', 'status': 422, 'message':
'invalid input error', 'details': [{'type': 'value_error', 'loc': ['body',
'response_format', 'type'], 'msg': "Value error, Response format was
json_schema but must be either 'text' or 'json_object'.", 'input':
'json_schema'}]}}
```

`json_object` works and returns parseable JSON, so the model can be asked for
JSON, just not for a particular shape of it. Nothing was binary-searched here
because there is no grammar to search. Note that an enforced condition on this
model is not a weakly enforced condition, it is an unenforced one, and the
422 arrives before any token is generated.

## qwen3.5-4b, deployment absent

Not reached. The `vllm_4b` transport needs `VLLM_4B_ENDPOINT`, which is not set
in this checkout, and the client refuses to build without it:

```
RuntimeError: the vllm_4b transport needs VLLM_4B_ENDPOINT and VLLM_API_KEY in
the environment
```

`VLLM_API_KEY` and `VLLM_9B_ENDPOINT` are both present, so this is one missing
variable and not a dead host. `VLLM_27B_ENDPOINT` is missing too.

## Regex features in a pattern

A `pattern` on a string property is the cheapest way to pin notation, and the
three backends measured disagree about what a pattern may contain. Each feature
was sent alone, in a schema with one string property.

| feature | pattern | qwen3.5-9b | gpt-oss-120b | deepseek-v3.2 |
|---|---|---|---|---|
| anchor | `^abc$` | compiles | compiles | compiles |
| character class | `^[A-Za-z]+$` | compiles | compiles | compiles |
| bounded repeat | `^a{2,4}$` | compiles | compiles | compiles |
| nested group, alternation | `^(a(b\|c)d)+$` | compiles | compiles | compiles |
| non-greedy | `^a.*?b$` | compiles | compiles | compiles |
| lookahead | `^P(?!$)[A-Z]*$` | refused, 400 | refused, empty 200 | compiles, not enforced |
| lookbehind | `^a(?<=a)b$` | refused, 400 | refused, empty 200 | refused, empty 200 |
| backreference | `^(a)\1$` | refused, 400 | refused, empty 200 | refused, empty 200 |

vLLM is the only one that explains itself, and it names the feature and points
at the offending characters:

```
Error code: 400 - {'error': {'message': 'Grammar error: regex parse error:
    ^P(?!$)[A-Z]*$
      ^^^
error: look-around, including look-ahead and look-behind, is not supported',
'type': 'BadRequestError', 'param': None, 'code': 400}}
```

```
Error code: 400 - {'error': {'message': 'Grammar error: regex parse error:
    ^(a)\1$
        ^^
error: backreferences are not supported', 'type': 'BadRequestError', 'param':
None, 'code': 400}}
```

The duration pattern the corpus used to carry fails there exactly as recorded:

```
Error code: 400 - {'error': {'message': 'Grammar error: regex parse error:
    ^P(?!$)([0-9]+Y)?([0-9]+M)?([0-9]+W)?([0-9]+D)?(T(?!$)([0-9]+H)?([0-9]+M)?([0-9]+S)?)?$
      ^^^
error: look-around, including look-ahead and look-behind, is not supported'}}
```

The pattern in the corpus now compiles on all three.

The worst case is not the refusal. `deepseek-v3.2` accepts a lookahead and
ignores it. Asked for a value under `^P(?!$)[A-Z]*$`, it answered `P` on two of
three tries, and under the old duration pattern it answered `P` on three of
three. `P` is the one string that `(?!$)` exists to refuse. A backend that drops
the lookaround silently admits exactly the value the pattern was written to
block, and nothing in the response says so. Everything the other two backends
accept, they enforce: on `gpt-oss-120b` the anchor, class, repeat and nested
group all produced matching values.

## Who pays for the schema

Whether a grammar costs input tokens is a property of the host, not of the
format. The same 75,873-byte schema with 2,000 properties, against a seven-token
prompt:

| model | prompt tokens, tiny schema | prompt tokens, 2,000 properties |
|---|---|---|
| gpt-5-mini | 46 | 17,030 |
| claude-haiku-4-5 | 184 | 1,576 at 60 properties |
| mistral-small-2603 | 90 | 1,002 at 60 properties |
| llama-3.3-70b-instruct | 37 | 37 |
| gpt-oss-120b | 69 | 69 |
| qwen3.5-9b | 12 | 12 |

This corrects something the hosted-provider sections above imply. On llama the
schema is not billed, yet an oversized one is still refused for
`Request context length (131,073 tokens)`. The word in that message is
`Estimated`: the gateway sizes the request to decide whether to admit it and
does not charge what it counted. The practical consequence is the same, a large
grammar can make a request inadmissible, but it is an admission check and not a
bill. Three of the six hosts checked bill the schema and three do not.

## Without a grammar

Every value that a provider rejected as a grammar was accepted when the same
schema was pasted into the prompt and no `response_format` was sent.

| model | required properties | optional properties | enum values |
|---|---|---|---|
| claude-haiku-4-5 | 74, accepted | 20, accepted | 1,200, accepted |
| claude-sonnet-5 | 73, accepted | 20, accepted | 1,200, accepted |
| gpt-5-mini | 5,001, accepted | 5,001, accepted | 1,001, accepted |
| gpt-5-nano | 5,001, accepted | 5,001, accepted | 1,001, accepted |
| llama-3.3-70b-instruct | 5,001, accepted | 5,001, accepted | 1,001, accepted |
| mistral-small-2603 | 5,001, accepted | 5,001, accepted | 1,001, accepted |

The limits are compile-time. Nothing about the task gets harder at 74
properties; only the decoder refuses to be built. The ceiling moves from a hard
400 to a context budget the moment the grammar is dropped.

## What this means for the pipeline

**Anthropic cannot take a flat catalogue.** 73 properties and 16 optional ones
is below any realistic class with optional fields, and far below a union over
classes: 48 `anyOf` arms and 29 `$defs` are the real ceilings for a catalogue
expressed as a choice. A schema that any other provider compiles without
noticing is a 400 here.

**Required beats optional by more than four to one on Anthropic.** Where a field
can be made required and nullable rather than optional, the same object fits in
one request instead of none.

**OpenAI's 1,000 enum values is the binding constraint for a unit vocabulary,
and it is global.** Splitting one enum over ten properties buys nothing. A
catalogue above 1,000 terms has to be selected down before the grammar is built,
which is what the select-then-fill pipeline already does, or expressed as
`anyOf` over `$defs`, which draws on the 5,000 parameter budget instead and so
is five times larger.

**Ten levels of nesting on OpenAI is the one limit the gateway cannot mask.**
The others on that resource stop at 31 levels for transport reasons, so a schema
that nests deeply is untestable on this account regardless of provider.

**Half the hosts bill the grammar as input and half do not.** Where it is
billed, a large catalogue competes with the document for room and `$defs` with
one reference each is the most expensive way to write one. Where it is free, the
same condition costs a fraction of the tokens, so cost per cell depends on the
host and not only on the condition.

**Open models have no count limits worth planning around.** Llama, Mistral and
DeepSeek accepted every count probe up to the context window or the patience of
the client. A condition that fails on Claude and passes on Llama is measuring
the compiler, not the model, and the benchmark has to say which it meant.

**Two backends fail silently and one cannot be constrained at all.** An
oversized schema on `gpt-oss-120b`, and an unsupported regex feature on
`gpt-oss-120b` or `deepseek-v3.2`, come back as HTTP 200 with no completion,
which a runner will record as a transport fault rather than as a refused
condition. `phi-4` takes no schema whatever, so an enforced arm on it is an
unenforced arm with a misleading name. Both need checking at the point where a
cell is recorded, not in the aggregate.

**A pattern is only portable if it is plain.** Anchors, classes, bounded
repeats, alternation and non-greedy quantifiers compile everywhere measured.
Lookaround and backreferences compile nowhere that enforces them, and on
`deepseek-v3.2` a lookahead compiles and is then ignored, which is worse than a
refusal because the grammar silently stops enforcing the thing it was added for.
