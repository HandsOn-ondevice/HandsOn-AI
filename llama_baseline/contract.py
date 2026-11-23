"""Strict JSON scoring only; never infer or repair a model prediction."""
import json

FIELDS = {"type", "function", "arguments", "reason", "question"}
SESSIONS = {"start", "pause", "resume", "end"}
STEPS = {"complete", "repeat", "previous", "undo_complete", "help"}
TOPICS = {"materials", "cautions", "completion", "confirmation", "general", "tools", "method"}
SENSORS = {"temperature", "voltage", "current", "illuminance", "all"}


def _unique_object(pairs):
    output = {}
    for key, value in pairs:
        if key in output:
            raise ValueError("duplicate JSON key: " + key)
        output[key] = value
    return output


def _reject_constant(value):
    raise ValueError("non-JSON numeric constant: " + value)


def parse_prediction(raw, reason_codes):
    value = json.loads(raw.strip(), object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    if not isinstance(value, dict) or set(value) != FIELDS:
        raise ValueError("requires exactly type/function/arguments/reason/question")
    kind, function, arguments = value["type"], value["function"], value["arguments"]
    if kind not in {"command", "clarification", "no_op"} or not isinstance(arguments, dict):
        raise ValueError("invalid type or arguments")
    if kind != "command":
        if function is not None or arguments or value["reason"] not in reason_codes[kind]:
            raise ValueError("invalid non-command function/arguments/reason")
        if kind == "clarification" and not (isinstance(value["question"], str) and value["question"].strip()):
            raise ValueError("clarification needs a nonempty question")
        if kind == "no_op" and value["question"] is not None:
            raise ValueError("no_op question must be null")
        return value
    if value["reason"] is not None or value["question"] is not None:
        raise ValueError("command metadata must be null")
    valid = False
    if function == "session_control":
        valid = set(arguments) == {"action"} and arguments["action"] in SESSIONS
    elif function == "step_control":
        action = arguments.get("action")
        valid = action in STEPS and set(arguments) == ({"action", "topic"} if action == "help" else {"action"})
        if action == "help":
            valid = valid and arguments.get("topic") in TOPICS
    elif function == "read_sensor":
        valid = set(arguments) == {"sensor"} and arguments["sensor"] in SENSORS
    elif function == "validate_current_step":
        valid = not arguments
    elif function == "set_actuator":
        valid = set(arguments) == {"device", "state"} and arguments["device"] == "led" and arguments["state"] in {"on", "off"}
    elif function == "record_observation":
        valid = set(arguments) == {"text"} and isinstance(arguments["text"], str) and bool(arguments["text"].strip())
    if not valid:
        raise ValueError("unknown function or invalid function arguments")
    return value


def score(raw, expected, reason_codes):
    try:
        actual = parse_prediction(raw, reason_codes)
        matches = {key + "_match": actual[key] == expected[key] for key in ("type", "function", "arguments", "reason")}
        return {"actual": actual, "schema_valid": True, "parse_error": None, **matches,
                "action_match": all(matches[key + "_match"] for key in ("type", "function", "arguments")),
                "contract_match": all(matches.values())}
    except (ValueError, TypeError, KeyError) as exc:
        return {"actual": None, "schema_valid": False, "parse_error": str(exc),
                **{key + "_match": False for key in ("type", "function", "arguments", "reason")},
                "action_match": False, "contract_match": False}
