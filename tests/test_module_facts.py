from lanky.check import check_path
from lanky.ledger import Fact, Status
from lanky.plugins import registry


def test_optional_module_facts_enter_the_normal_ledger(tmp_path, monkeypatch):
    class ModuleTheory:
        name = "test-module-facts"

        def facts(self, obj):
            return ()

        def module_facts(self, module):
            if hasattr(module, "owned"):
                yield Fact(id="one", kind="plugin-test", statement=module.owned)
                yield Fact(id="one", kind="plugin-test", statement="another declaration")

    monkeypatch.setattr(registry, "theories", [*registry.theories, ModuleTheory()])
    path = tmp_path / "declarations.py"
    path.write_text('owned = "a local declaration"\n')
    fact = check_path(path)["one"]
    assert fact.status is Status.ASSUMED
    assert fact.statement == "a local declaration"
    assert fact.provenance["duplicate_claims"]
    path.write_text('unrelated = "a different execution"\n')
    assert not list(check_path(path))
