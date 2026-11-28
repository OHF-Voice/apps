# Speech-to-Phrase

Constrained Wyoming speech-to-text for Home Assistant. Recognizes a curated,
user-tunable subset of commands (your custom sentences + selectable built-ins),
trained per language with domain-scoped entity names.

See [DOCS.md](DOCS.md) for usage, and
[docs/MODEL_COVERAGE.md](docs/MODEL_COVERAGE.md) for which languages are
supported and what the gaps need.

## Command-line options

The add-on starts `src/app.py`, which runs the Wyoming speech-to-text server
and the configuration web UI in one process. The add-on options in
[DOCS.md](DOCS.md#options) map to some of these flags; the rest are fixed by
the start script or meant for development and testing.

| Option | Environment variable | Default | Description |
|---|---|---|---|
| `--data` | `DATA_DIR` | `./data` (add-on: `/data`) | Data directory. Per-language settings and grammars are stored below it. |
| `--language` | | `en` | Language to recognize. |
| `--backend` | | `auto` | Recognizer backend: `auto`, `nemo`, `citrinet` or `coqui`. `auto` picks a backend that has a model for the language. Not an add-on option. |
| `--model` | `MODEL_DIR` | | Model directory (development) or Hugging Face model name. If unset, derived from language and backend. |
| `--models-dir` | `MODELS_DIR` | `/data/models` | Directory where models are stored. |
| `--entities-file` | `ENTITIES_FILE` | | JSON file with entities, used when no Home Assistant token is set (development). If unset, a built-in fixture is used. |
| `--slot-lists-file` | `SLOT_LISTS_FILE` | | JSON file with language slot lists (for example colors). If unset, a built-in fixture is used. |
| `--hass-api` | `HASS_API` | `http://supervisor/core/api` | Home Assistant API URL. |
| `--hass-token` | `SUPERVISOR_TOKEN` | | Home Assistant access token. |
| `--default-importance` | | `usable` | Which built-in commands are enabled the first time a language is set up: `required`, `usable`, `complete` or `optional`. Ignored once the language has been set up. |
| `--no-sentence-triggers` | | | Don't add automation sentence-trigger phrases to the grammar. |
| `--no-question-answers` | | | Don't add `assist_satellite.ask_question` answers to the grammar. |
| `--refresh-interval` | `REFRESH_INTERVAL` | `600` | Seconds between checks for entity, area and floor changes. `0` disables the checks. |
| `--host` | | `0.0.0.0` | Host of the web UI. |
| `--port` | | `8099` | Port of the web UI. |
| `--wyoming-uri` | `WYOMING_URI` | `tcp://0.0.0.0:10300` | URI of the Wyoming speech-to-text server. |
| `--intent-uri` | `INTENT_URI` | `tcp://0.0.0.0:10500` | URI of the Wyoming intent service. Only used with `--intent`. |
| `--max-score` | | per model/backend | Score gate: a decode is accepted only at or below this score. If unset, English Parakeet `3.8`, other NeMo CTC models `5.0`, Coqui `2.0`. A value set in the web UI takes precedence. |
| `--token-bonus` | | per backend | Word-insertion reward per emitted token (`0` = off). If unset, NeMo `2.0`, Coqui `0.0`. |
| `--vad-silence-seconds` | | | Enable pySilero endpointing and return the transcript after this much silence following a command. If unset, the server waits for `AudioStop`. |
| `--no-wyoming` | | | Serve only the web UI, not the Wyoming speech-to-text server. |
| `--intent` | | off | Also serve the Wyoming intent service (experimental). |
| `--debug` | | off | Debug logging. |

`src/wyoming_server.py` can also run the speech-to-text server on its own,
without the web UI. It accepts `--uri`, `--backend`, `--model`, `--models-dir`,
`--language`, `--max-score`, `--token-bonus`, `--vad-silence-seconds`,
`--debug` and the required `--grammar` (path to a compiled `grammar.fst`).

## Web UI settings

Settings made in the web UI are stored per language in
`<data>/<language>/settings.json`:

| Key | Description |
|---|---|
| `max_score` | Overrides the score gate (`0.1` to `50`). Takes effect on the next utterance, without a retrain. |
| `sentence_triggers` | Whether automation sentence-trigger phrases are part of the grammar. Changing it retrains. |
| `question_answers` | Whether `assist_satellite.ask_question` answers are part of the grammar. Changing it retrains. |
| `numeric_ranges` | Values allowed for numeric lists. A list that is not present uses its recommended values, `null` means the full range. Changing it retrains. |

Which built-in commands and domains are enabled is stored in
`<data>/<language>/enabled.json`, custom commands in `custom_commands.json` next to it.
See [DOCS.md](DOCS.md#configuration-ui) for how these settings are used.
