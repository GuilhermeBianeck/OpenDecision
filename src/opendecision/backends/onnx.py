"""CPU ONNX inference for locally exported, content-addressed encoder artifacts."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from opendecision.backends.catalog import MODEL_SPECS, backend_options
from opendecision.backends.largha import (
    DEFAULT_TEMPERATURES,
    MAX_OPTIONS,
    LarghaProtocolMixin,
    load_largha_tokenizer,
    parse_largha_temperatures,
)
from opendecision.backends.transformers import TransformersBackend
from opendecision.errors import BackendError
from opendecision.memory import check_memory

if TYPE_CHECKING:
    from opendecision.schemas import DecisionRequest, StatementRequest


ENCODER_ONNX_FAMILIES = frozenset({"nli", "reranker", "largha"})


def hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def manifest_identity(manifest: dict[str, Any]) -> str:
    """Content identity binds the graph, tokenizer, source pin, readout and quantization."""
    keys = [k for k in ("format", "source", "readout", "precision", "files") if k in manifest]
    content = {key: manifest[key] for key in keys}
    return hashlib.sha256(
        json.dumps(content, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def read_manifest(directory: Path) -> dict[str, Any]:
    try:
        manifest = json.loads((directory / "opendecision-manifest.json").read_text())
        if manifest["format"] != "opendecision-onnx-v1":
            raise ValueError("unsupported manifest format")
        source = manifest["source"]
        source_name = source["name"]
        if source_name not in MODEL_SPECS:
            raise ValueError(f"unknown source model {source_name!r}")
        spec = MODEL_SPECS[source_name]
        if spec["family"] not in ENCODER_ONNX_FAMILIES:
            raise ValueError(
                f"ONNX export supports encoder families {sorted(ENCODER_ONNX_FAMILIES)}, "
                f"not {spec['family']!r}"
            )
        if any(source[key] != spec[key] for key in ("model_id", "revision")):
            raise ValueError("source identity does not match the audited checkpoint")
        if "family" in source and source["family"] != spec["family"]:
            raise ValueError("source family does not match the audited checkpoint")
        if spec["family"] == "largha" and "readout" not in manifest:
            raise ValueError("largha ONNX manifest must declare largha_marker_head readout")
        if "readout" in manifest:
            readout = manifest["readout"]
            if not isinstance(readout, dict) or readout.get("family") != spec["family"]:
                raise ValueError("manifest readout does not match the source family")
            if spec["family"] == "largha":
                if readout.get("mode") != "largha_marker_head":
                    raise ValueError("largha ONNX manifest must declare largha_marker_head readout")
                raw_temps = readout.get("temperatures")
                if raw_temps is None or isinstance(raw_temps, (str, bytes, dict)):
                    raise ValueError("largha ONNX manifest readout must include temperatures")
                parse_largha_temperatures(raw_temps)
            elif readout.get("mode") != "sequence_classification":
                raise ValueError(
                    "encoder ONNX manifest must declare sequence_classification readout"
                )
        if manifest["precision"] not in {"float32", "int8-dynamic"}:
            raise ValueError("unsupported precision")
        files = manifest["files"]
        if (
            not {"model.onnx", "config.json", "tokenizer_config.json", "tokenizer.json"}
            <= files.keys()
        ):
            raise ValueError("manifest is missing required model or tokenizer files")
        for filename, digest in files.items():
            if (
                Path(filename).name != filename
                or "/" in filename
                or "\\" in filename
                or filename in {".", ".."}
            ):
                raise ValueError("manifest paths must be plain filenames")
            if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                raise ValueError("invalid file digest")
        if manifest["artifact_sha256"] != manifest_identity(manifest):
            raise ValueError("manifest identity mismatch")
        return manifest
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise BackendError(
            "Invalid ONNX artifact. Export it with scripts/export_onnx.py; "
            f"manifest validation failed: {exc}"
        ) from exc


class OnnxBackend(LarghaProtocolMixin, TransformersBackend):
    """Use ONNX Runtime CPU with the identical serialization as the source encoder."""

    def __init__(self, *, model_path: str, device: str = "cpu", **kwargs: Any) -> None:
        if device not in {"auto", "cpu"}:
            raise BackendError("The ONNX backend supports device='cpu' only.")
        self._directory = Path(model_path).expanduser().resolve()
        self._manifest = read_manifest(self._directory)
        source = self._manifest["source"]
        requested_precision = kwargs.pop("precision", None)
        if requested_precision is not None and requested_precision != self._manifest["precision"]:
            raise BackendError("ONNX precision is fixed by its export manifest.")
        super().__init__(**backend_options(source["name"]), device="cpu", **kwargs)
        self.name = "onnx"
        self.model_id = source["model_id"] + "/onnx"
        self.revision = "sha256:" + self._manifest["artifact_sha256"]
        self.precision = self._manifest["precision"]
        self.max_options = MAX_OPTIONS if self.family == "largha" else 256
        readout = self._manifest.get("readout") or {}
        self._temperatures = parse_largha_temperatures(
            readout.get("temperatures", DEFAULT_TEMPERATURES)
        )
        self._model_file_size_bytes = None
        self._input_names: set[str] = set()

    @property
    def supports_statements(self) -> bool:
        return self.family in {"nli", "largha"}

    @property
    def metadata(self) -> dict[str, Any]:
        meta = {
            **super().metadata,
            "runtime": "onnxruntime",
            "provider": "CPUExecutionProvider",
            "source_model": self._manifest["source"],
            "artifact_sha256": self._manifest["artifact_sha256"],
        }
        if "readout" in self._manifest:
            meta["readout"] = self._manifest["readout"]
        if self.family == "largha":
            meta["max_options"] = self.max_options
            meta["scoring"] = "single-pass marker-gathered head with canonical choice ordering"
            meta["temperatures"] = list(self._temperatures)
        return meta

    def load(self) -> None:
        with self._lock:
            if self._model is not None:
                return
            started = time.perf_counter()
            # Hash all tokenizer/graph files as well as binding their names in the identity.
            # Run before library imports so tampering fails quickly and predictably.
            manifest_file = self._directory / "opendecision-manifest.json"
            if not manifest_file.is_file() or manifest_file.is_symlink():
                raise BackendError(
                    "ONNX artifact integrity check failed for opendecision-manifest.json."
                )
            for filename, expected in self._manifest["files"].items():
                path = self._directory / filename
                if not path.is_file() or path.is_symlink() or hash_file(path) != expected:
                    raise BackendError(f"ONNX artifact integrity check failed for {filename}.")
            allowed_files = {"opendecision-manifest.json", *self._manifest["files"]}
            for entry in sorted(self._directory.iterdir(), key=lambda p: p.name):
                if entry.name in allowed_files:
                    continue
                if entry.is_symlink() or entry.is_file():
                    raise BackendError(
                        f"Unexpected unmanifested file in ONNX artifact directory: {entry.name}."
                    )
                if entry.is_dir():
                    for sub in sorted(entry.rglob("*"), key=lambda p: str(p)):
                        if sub.is_symlink() or sub.is_file():
                            rel = sub.relative_to(self._directory).as_posix()
                            raise BackendError(
                                f"Unexpected unmanifested file in ONNX artifact directory: {rel}."
                            )
            check_memory(MODEL_SPECS[self._manifest["source"]["name"]], device="cpu")
            try:
                import onnxruntime as ort
                from transformers import AutoTokenizer
            except ImportError as exc:
                raise BackendError(
                    "Install ONNX support: pip install -e '.[inference,onnx]'"
                ) from exc
            try:
                config = json.loads((self._directory / "config.json").read_text(encoding="utf-8"))
                if self.family == "nli":
                    labels = {
                        str(value).lower(): int(key) for key, value in config["id2label"].items()
                    }
                    self._entailment_index = labels["entailment"]
                    self._neutral_index = labels.get("neutral")
                    self._contradiction_index = labels.get("contradiction")
                elif self.family == "reranker":
                    if int(config.get("num_labels", 1)) != 1:
                        raise ValueError("reranker ONNX config must have num_labels == 1")
                elif self.family == "largha":
                    if "readout" in self._manifest and "temperatures" in self._manifest["readout"]:
                        self._temperatures = parse_largha_temperatures(
                            self._manifest["readout"]["temperatures"]
                        )
                    elif "rl_agent_config.json" in self._manifest["files"]:
                        rcfg = json.loads(
                            (self._directory / "rl_agent_config.json").read_text(encoding="utf-8")
                        )
                        self._temperatures = parse_largha_temperatures(rcfg.get("temperature"))
                tokenizer = (
                    load_largha_tokenizer(self._directory)
                    if self.family == "largha"
                    else AutoTokenizer.from_pretrained(
                        str(self._directory), local_files_only=True, trust_remote_code=False
                    )
                )
                session = ort.InferenceSession(
                    str(self._directory / "model.onnx"), providers=["CPUExecutionProvider"]
                )
                output_names = [output.name for output in session.get_outputs()]
                if "logits" not in output_names:
                    raise ValueError("ONNX graph must expose logits output")
                self._input_names = {field.name for field in session.get_inputs()}
                if self.family == "largha":
                    required_inputs = {"input_ids", "attention_mask", "marker_pos", "qtype"}
                    if not required_inputs <= self._input_names:
                        raise ValueError(
                            "largha ONNX graph must expose input_ids, attention_mask, "
                            "marker_pos, and qtype inputs"
                        )
                self._model_file_size_bytes = sum(
                    (self._directory / filename).stat().st_size
                    for filename in self._manifest["files"]
                    if filename.endswith((".onnx", ".onnx_data", ".data"))
                )
                self._tokenizer = tokenizer
                if self.family == "largha":
                    self._largha_special_ids()
            except BackendError:
                self._tokenizer = None
                raise
            except Exception as exc:
                self._tokenizer = None
                raise BackendError(
                    f"Cannot load ONNX artifact: {type(exc).__name__}: {exc}"
                ) from exc
            self._model = session
            self.load_time_ms = (time.perf_counter() - started) * 1000

    def _infer_chunk(
        self, chunk: list[tuple[str, str | None]], columns: list[int]
    ) -> list[list[float]]:
        """Run one sequence-classification microbatch through ONNX Runtime."""
        encoded = self._tokenizer(
            [pair[0] for pair in chunk],
            text_pair=[pair[1] for pair in chunk],
            padding=True,
            truncation=False,
            return_tensors="np",
        )
        inputs = {name: value for name, value in encoded.items() if name in self._input_names}
        logits = self._model.run(["logits"], inputs)[0]
        series = [logits[:, column].astype(float).tolist() for column in columns]
        return [list(row) for row in zip(*series)]

    def _infer_largha_chunk(
        self, chunk: list[tuple[list[int], list[int], int, list[int]]]
    ) -> list[list[float]]:
        """Run one single-pass Largha marker-head microbatch through ONNX Runtime."""
        import numpy as np

        ids, att, mpos, qtypes = self._collate_largha_lists(chunk)
        inputs = {
            "input_ids": np.asarray(ids, dtype=np.int64),
            "attention_mask": np.asarray(att, dtype=np.int64),
            "marker_pos": np.asarray(mpos, dtype=np.int64),
            "qtype": np.asarray(qtypes, dtype=np.int64),
        }
        logits = self._model.run(["logits"], inputs)[0]
        return logits.astype(float).tolist()

    def score_batch(self, requests: list[DecisionRequest]) -> list[list[float]]:
        if self.family != "largha":
            return super().score_batch(requests)
        if not requests:
            return []
        with self._lock:
            self.load()
            self._truncated_candidates = 0
            return self._score_largha_decisions(requests)

    def score_statements(self, requests: list[StatementRequest]) -> list[list[float]]:
        if self.family != "largha":
            return super().score_statements(requests)
        if not requests:
            return []
        with self._lock:
            self.load()
            self._truncated_candidates = 0
            return self._score_largha_statements(requests)

    def score_mixed(
        self,
        decisions: list[DecisionRequest],
        statements: list[StatementRequest],
    ) -> tuple[list[list[float]], list[list[float]]]:
        with self._lock:
            if not decisions and not statements:
                self._last_truncated = []
                self._last_statement_truncated = []
                self._truncated_candidates = 0
                return [], []
            if self.family != "largha":
                self._last_truncated = []
                self._last_statement_truncated = []
                self._truncated_candidates = 0
                d_rows = super().score_batch(decisions) if decisions else []
                d_trunc = list(self._last_truncated)
                d_truncated_candidates = self._truncated_candidates
                s_rows = super().score_statements(statements) if statements else []
                s_truncated_candidates = self._truncated_candidates if statements else 0
                self._last_truncated = d_trunc
                self._truncated_candidates = d_truncated_candidates + s_truncated_candidates
                return d_rows, s_rows
            self.load()
            self._truncated_candidates = 0
            return self._score_largha_mixed(decisions, statements)
