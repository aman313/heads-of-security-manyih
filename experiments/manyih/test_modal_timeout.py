"""CPU-only launcher tests; never import Modal, register an App, or read secrets."""

from __future__ import annotations
import __future__

import ast
import hashlib
import io
import json
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

LAUNCHER = Path(__file__).with_name("modal_app.py")
RUNTIME = Path(__file__).with_name("runtime.py")


class _FunctionDouble:
    def __init__(self):
        self.options = []
        self.calls = []

    def with_options(self, **kwargs):
        self.options.append(kwargs)
        return self

    def remote(self, *args):
        self.calls.append(args)
        return {"summary": {"offline_double": True}}


class ModalTimeoutTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        root = Path(self.temporary.name)
        (root / "experiments" / "manyih").mkdir(parents=True)
        self.tree = ast.parse(LAUNCHER.read_text())
        # Extract only pure validation and entrypoint functions. Module globals
        # deliberately excluded: image/App/Volume setup and _hf_secrets() cannot run.
        functions = [
            deepcopy(node)
            for node in self.tree.body
            if isinstance(node, ast.FunctionDef) and node.name in {"_validate_gpu_timeout_seconds", "main"}
        ]
        for function in functions:
            function.decorator_list = []
        self.namespace = {
            "Path": Path,
            "os": SimpleNamespace(environ={"MODAL_PROFILE": "aman313"}),
            "json": json,
            "hashlib": hashlib,
            "ROOT": root,
            "MODEL": "offline-model",
            "PROFILE": "aman313",
            "MAX_GPU_TIMEOUT_SECONDS": 86400,
            "preliminary": _FunctionDouble(),
            "download_model": _FunctionDouble(),
            "verify_cache": _FunctionDouble(),
        }
        module = ast.Module(body=functions, type_ignores=[])
        exec(compile(module, str(LAUNCHER), "exec", flags=__future__.annotations.compiler_flag), self.namespace)

    def call(self, **kwargs):
        output = io.StringIO()
        with redirect_stdout(output):
            self.namespace["main"](**kwargs)
        return json.loads(output.getvalue())

    def test_plan_explicitly_reports_unset_gpu_timeout_without_submitting(self):
        plan = self.call()
        self.assertIsNone(plan["config"]["gpu_timeout_seconds"])
        self.assertEqual(plan["missing_submission_settings"], ["--gpu-timeout-seconds"])
        self.assertEqual(self.namespace["preliminary"].calls, [])
        self.assertEqual(self.namespace["preliminary"].options, [])

    def test_gpu_submission_requires_explicit_timeout(self):
        with self.assertRaisesRegex(ValueError, "explicitly chosen"):
            self.call(go=True, revision="a" * 40)
        self.assertEqual(self.namespace["preliminary"].calls, [])

    def test_provider_ceiling_and_invalid_types(self):
        for value in (-1, 86401, 1.5, True, "3600"):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "integer"):
                self.call(gpu_timeout_seconds=value)
        plan = self.call(gpu_timeout_seconds=86400)
        self.assertEqual(plan["config"]["gpu_timeout_seconds"], 86400)
        self.assertEqual(plan["missing_submission_settings"], [])

    def test_selected_long_timeout_is_recorded_and_applied(self):
        self.call(go=True, revision="a" * 40, gpu_timeout_seconds=7200)
        function = self.namespace["preliminary"]
        self.assertEqual(function.options, [{"timeout": 7200}])
        self.assertEqual(function.calls[0][0]["gpu_timeout_seconds"], 7200)
        report = self.namespace["ROOT"] / "runs/modal/preliminary-v1/preliminary.json"
        self.assertTrue(report.is_file())

    def test_cpu_steps_need_no_gpu_timeout_and_no_dynamic_override(self):
        for step in ("download", "verify"):
            self.call(step=step, run_id=step, revision="a" * 40, go=True)
        self.assertEqual(len(self.namespace["download_model"].calls), 1)
        self.assertEqual(len(self.namespace["verify_cache"].calls), 1)
        self.assertEqual(self.namespace["preliminary"].options, [])

    def test_workspace_guard_and_experiment_limits_remain(self):
        self.namespace["os"].environ["MODAL_PROFILE"] = "wrong-workspace"
        with self.assertRaisesRegex(ValueError, "refusing another workspace"):
            self.call(gpu_timeout_seconds=7200)
        self.namespace["os"].environ["MODAL_PROFILE"] = "aman313"
        with self.assertRaisesRegex(ValueError, "preliminary limits"):
            self.call(families=33, gpu_timeout_seconds=7200)

    def test_gpu_decorator_has_no_blanket_timeout_and_cpu_timeouts_stay(self):
        timeouts = {}
        for node in self.tree.body:
            if isinstance(node, ast.FunctionDef) and node.name in {"preliminary", "download_model", "verify_cache"}:
                decorator = node.decorator_list[0]
                timeouts[node.name] = next(
                    (keyword.value.value for keyword in decorator.keywords if keyword.arg == "timeout"), None
                )
        self.assertEqual(timeouts, {"download_model": 1800, "verify_cache": 300, "preliminary": None})

    def test_runtime_no_longer_skips_stages_at_fixed_elapsed_time(self):
        tree = ast.parse(RUNTIME.read_text())
        runtime = next(
            node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "run_preliminary"
        )
        for node in ast.walk(runtime):
            if isinstance(node, ast.If):
                timed_calls = [
                    child
                    for child in ast.walk(node.test)
                    if isinstance(child, ast.Call)
                    and isinstance(child.func, ast.Attribute)
                    and child.func.attr == "monotonic"
                ]
                self.assertEqual(timed_calls, [], "wall-clock phase gates must not silently skip planned stages")


if __name__ == "__main__":
    unittest.main()
