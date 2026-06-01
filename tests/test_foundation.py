"""Tests for Phase 1 foundation modules."""

import pytest

from optix.config import OptixConfig
from optix.state.session import SessionState
from optix.state.design_store import DesignStore
from optix.state.history import OperationHistory
from optix.tools.base import ToolResult
from optix.agent.tools_registry import ToolsRegistry


class TestConfig:
    def test_from_env(self):
        config = OptixConfig.from_env()
        assert config.model is not None
        assert config.max_tokens > 0

    def test_ensure_dirs(self, tmp_path):
        config = OptixConfig(output_dir=tmp_path / "output")
        config.ensure_dirs()
        assert config.plots_dir.exists()
        assert config.data_dir.exists()
        assert config.exports_dir.exists()


class TestDesignStore:
    def test_store_and_get(self):
        ds = DesignStore()
        ds.store("lens1", {"efl": 50}, "optiland")
        assert ds.has("lens1")
        assert ds.get_obj("lens1") == {"efl": 50}

    def test_get_missing_raises(self):
        ds = DesignStore()
        with pytest.raises(KeyError):
            ds.get("nonexistent")

    def test_domain_check(self):
        ds = DesignStore()
        ds.store("sim1", {}, "fdtdx")
        with pytest.raises(TypeError):
            ds.get_obj("sim1", expected_domain="optiland")

    def test_undo(self):
        ds = DesignStore()
        ds.store("lens1", {"v": 1}, "optiland")
        ds.store("lens1", {"v": 2}, "optiland")
        assert ds.get_obj("lens1") == {"v": 2}
        assert ds.undo("lens1")
        assert ds.get_obj("lens1") == {"v": 1}
        assert not ds.undo("lens1")  # No more history

    def test_list_all(self):
        ds = DesignStore()
        ds.store("a", {}, "optiland")
        ds.store("b", {}, "fdtdx")
        result = ds.list_all()
        assert ("a", "optiland") in result
        assert ("b", "fdtdx") in result

    def test_delete(self):
        ds = DesignStore()
        ds.store("x", {}, "optiland")
        assert ds.delete("x")
        assert not ds.has("x")


class TestOperationHistory:
    def test_record_and_recent(self):
        h = OperationHistory()
        h.record("tool1", "d1", {}, True, "ok")
        h.record("tool2", "d2", {}, False, "fail")
        recent = h.recent(5)
        assert len(recent) == 2
        assert recent[0].tool_name == "tool1"
        assert recent[1].success is False

    def test_for_design(self):
        h = OperationHistory()
        h.record("t1", "lens_a", {}, True, "ok")
        h.record("t2", "lens_b", {}, True, "ok")
        h.record("t3", "lens_a", {}, True, "ok")
        assert len(h.for_design("lens_a")) == 2

    def test_max_entries(self):
        h = OperationHistory(max_entries=5)
        for i in range(10):
            h.record(f"t{i}", None, {}, True, f"op{i}")
        assert len(h) == 5


class TestToolResult:
    def test_ok(self):
        r = ToolResult.ok("success", data={"efl": 50}, files=["a.png"])
        assert r.success
        assert r.error is None
        assert "a.png" in r.files

    def test_fail(self):
        r = ToolResult.fail("something broke")
        assert not r.success
        assert "something broke" in r.error

    def test_to_content_blocks(self):
        r = ToolResult.ok("worked", files=["plot.png"])
        text = r.to_content_blocks()
        assert "worked" in text
        assert "plot.png" in text


class TestToolsRegistry:
    def test_loads_tools(self):
        config = OptixConfig()
        session = SessionState(config)
        registry = ToolsRegistry(session)
        assert registry.tool_count() > 0

    def test_tool_definitions_valid(self):
        config = OptixConfig()
        session = SessionState(config)
        registry = ToolsRegistry(session)
        defs = registry.get_tool_definitions()
        for d in defs:
            assert "name" in d
            assert "description" in d
            assert "input_schema" in d
            assert d["input_schema"]["type"] == "object"

    def test_dispatch_unknown_tool(self):
        config = OptixConfig()
        session = SessionState(config)
        registry = ToolsRegistry(session)
        result = registry.dispatch("nonexistent_tool", {})
        assert not result.success
