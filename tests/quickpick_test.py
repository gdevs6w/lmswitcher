"""Quick-pick menu: grouping, filtering and cursor movement."""

import _isolate

_isolate.self_check()

from switcher.config import Build, Profile  # noqa: E402
from switcher.quickpick import (  # noqa: E402
    _first_item,
    _move,
    rows,
    running_by_profile,
)

BUILDS = [
    Build(
        name="llama-6311",
        path=r"C:\llama",
        tags=["cuda"],
        profiles=[Profile(name="qwen3-14b", port=8081), Profile(name="gemma", port=8082)],
    ),
    Build(
        name="strata",
        path=r"C:\strata",
        profiles=[Profile(name="mixtral", port=8090, config="strata-mixtral.json")],
    ),
    Build(name="empty", path=r"C:\empty"),  # no profiles -> never shown
]


def main() -> None:
    table = rows(BUILDS)
    kinds = [r.kind for r in table]
    assert kinds == ["header", "item", "item", "header", "item"], kinds
    assert table[0].text == "llama-6311  [cuda]", table[0].text
    assert "strata-mixtral.json" in table[4].text, table[4].text

    # Filter matches profile name -> only that build/profile shows.
    table = rows(BUILDS, "gemma")
    assert [r.kind for r in table] == ["header", "item"], table

    # Filter matches build name -> all of its profiles show.
    table = rows(BUILDS, "llama")
    assert [r.kind for r in table] == ["header", "item", "item"], table

    # Nonsense filter -> empty.
    assert rows(BUILDS, "zzz") == []

    # Cursor movement skips headers and wraps around.
    table = rows(BUILDS)
    assert _first_item(table) == 1
    assert _move(table, 1, -1) == 4  # wraps past the first header
    assert _move(table, 4, 1) == 1

    # A live server maps to the profile with the same build + port, and the
    # row carries its status so the menu can mark it.
    from types import SimpleNamespace

    server = SimpleNamespace(
        pid=1, build_name="llama-6311", port=8082, status="listening", cmdline=[]
    )
    live = running_by_profile(BUILDS, [server])
    assert live == {id(BUILDS[0].profiles[1]): server}, live
    marked = rows(BUILDS, running=live)
    gemma_row = next(r for r in marked if r.profile and r.profile.name == "gemma")
    assert "● listening" in gemma_row.text, gemma_row.text
    qwen_row = next(r for r in marked if r.profile and r.profile.name == "qwen3-14b")
    assert "●" not in qwen_row.text, qwen_row.text

    # pick() itself blocks on raw console input and is exercised manually;
    # everything it renders/decides is covered above.
    print("quickpick ok")


if __name__ == "__main__":
    main()
    print("all ok")
