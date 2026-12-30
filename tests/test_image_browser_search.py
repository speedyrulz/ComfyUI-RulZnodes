"""RulZ Image Browser backend: searching a folder and its subfolders."""
import json
import os
import threading
from types import SimpleNamespace

import pytest

from test_person_select_browser import _Get, _img, ib, run  # noqa: F401  (ib is a fixture)

MB = 1024 * 1024


@pytest.fixture
def tree(tmp_path):
    root = tmp_path / "photos"
    for rel in ("a.png", "IMG_10.jpg", "IMG_2.jpg", "sub/c.jpg", "sub/deep/d.png", "Trip 2024/beach.png",
                ".hidden.png", ".git/e.png", "$RECYCLE.BIN/f.png", "notes.txt", "sub/readme.md"):
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        if rel.endswith((".png", ".jpg")):
            _img(path)
        else:
            path.write_text("not an image")
    return root


def _rels(result):
    return [image["rel"] for image in result["images"]]


def test_search_finds_images_in_subfolders_nearest_first(ib, tree):
    result = ib._search(str(tree))
    # The top folder first (in listing order: the pane sorts), then each level of subfolders
    # in natural order. Dot files, dot folders, $ folders and other files are left out.
    assert sorted(_rels(result)[:3]) == ["IMG_10.jpg", "IMG_2.jpg", "a.png"]
    assert _rels(result)[3:] == ["sub/c.jpg", "Trip 2024/beach.png", "sub/deep/d.png"]
    assert result["stopped"] is None and result["skipped"] == 0
    assert result["folders"] == 4  # photos, sub, Trip 2024, sub/deep: not .git or $RECYCLE.BIN
    image = next(i for i in result["images"] if i["rel"] == "sub/deep/d.png")
    assert image["name"] == "d.png"
    assert image["path"] == str(tree / "sub" / "deep" / "d.png")
    assert image["size"] == os.path.getsize(image["path"])
    assert image["mtime"] == int(os.path.getmtime(image["path"]))
    assert json.dumps(result)  # what the route sends


@pytest.mark.parametrize("query, expected", [
    ("deep", ["sub/deep/d.png"]),
    ("SUB", ["sub/c.jpg", "sub/deep/d.png"]),  # upper and lower case alike
    ("sub d", ["sub/deep/d.png"]),  # every word, anywhere in the path: "d" alone also matches c.jpg's "sub"
    ("2024 beach", ["Trip 2024/beach.png"]),  # a folder name finds its images
    ("img .jpg", ["IMG_10.jpg", "IMG_2.jpg"]),
    ("  ", None),  # no words: everything
    ("nothing", []),
])
def test_search_words_must_all_be_in_the_path(ib, tree, query, expected):
    everything = _rels(ib._search(str(tree)))
    found = _rels(ib._search(str(tree), ib.search_terms(query)))
    assert found == (everything if expected is None else expected)


def test_search_filters_by_date_and_file_size(ib, tree):
    day = 86400
    now = 2_000_000_000
    ages = {"a.png": 0, "IMG_10.jpg": 3, "IMG_2.jpg": 40, "sub/c.jpg": 400, "sub/deep/d.png": 1,
            "Trip 2024/beach.png": 10}
    for rel, age in ages.items():
        os.utime(tree / rel, (now - age * day + 5, now - age * day + 5))
    (tree / "sub" / "c.jpg").write_bytes(b"\xff" * (2 * MB))  # a big one; the name is all that matters here
    os.utime(tree / "sub" / "c.jpg", (now - 400 * day, now - 400 * day))

    def found(**limits):
        return sorted(_rels(ib._search(str(tree), **limits)))

    assert found(since=now - 7 * day) == sorted(["a.png", "IMG_10.jpg", "sub/deep/d.png"])
    assert found(before=now - 365 * day) == ["sub/c.jpg"]
    assert found(since=now - 30 * day, before=now - 2 * day) == ["IMG_10.jpg", "Trip 2024/beach.png"]
    assert found(min_size=MB) == ["sub/c.jpg"]
    assert found(max_size=MB) == sorted(set(ages) - {"sub/c.jpg"})
    assert found(min_size=MB, max_size=2 * MB) == []  # max_size is "less than"
    assert found(min_size=2 * MB, max_size=2 * MB + 1) == ["sub/c.jpg"]
    # The limit is in whole seconds, as the pane gets them: an image changed at exactly `since` is in.
    mtime = int(os.path.getmtime(tree / "a.png"))
    assert "a.png" in found(since=mtime) and "a.png" not in found(before=mtime)


def test_search_stops_at_the_result_limit(ib, tree):
    total = len(ib._search(str(tree))["images"])
    exact = ib._search(str(tree), max_results=total)
    assert len(exact["images"]) == total and exact["stopped"] is None  # all found: not "stopped"
    capped = ib._search(str(tree), max_results=2)
    assert len(capped["images"]) == 2 and capped["stopped"] == "results"
    assert all("/" not in rel for rel in _rels(capped))  # the nearest ones


def test_search_stops_at_the_time_limit(ib, tree):
    result = ib._search(str(tree), seconds=0)
    assert result["stopped"] == "time" and result["images"] == []


def test_search_time_limit_is_checked_inside_a_big_folder(ib, tmp_path, monkeypatch):
    for n in range(3000):
        (tmp_path / f"{n}.txt").write_text("")
    clock = iter(range(10**6))
    monkeypatch.setattr(ib.time, "monotonic", lambda: next(clock) * 0.0)  # frozen...
    result = ib._search(str(tmp_path), seconds=1)
    assert result["stopped"] is None
    ticks = iter([0.0, 0.0] + [5.0] * 10)  # ...then past the deadline at the first in-folder check
    monkeypatch.setattr(ib.time, "monotonic", lambda: next(ticks))
    assert ib._search(str(tmp_path), seconds=1)["stopped"] == "time"


def test_a_stopped_search_returns_none(ib, tree):
    stop = threading.Event()
    stop.set()
    assert ib._search(str(tree), stop=stop) is None


def test_search_does_not_follow_links_to_folders(ib, tree):
    try:
        os.symlink(tree, tree / "sub" / "loop", target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("no symlinks here")
    result = ib._search(str(tree))
    rels = _rels(result)
    assert len(rels) == len(set(rels)) == 6
    assert not any("loop" in rel for rel in rels)


def test_is_link_finds_symlinks_and_junctions(ib):
    def entry(symlink=False, junction=None, tag=0):
        e = SimpleNamespace(is_symlink=lambda: symlink,
                            stat=lambda follow_symlinks=True: SimpleNamespace(st_reparse_tag=tag))
        if junction is not None:
            e.is_junction = lambda: junction
        return e

    assert ib._is_link(entry(symlink=True))
    assert ib._is_link(entry(junction=True))
    assert not ib._is_link(entry(junction=False))
    # Python before 3.12 on Windows: the reparse tag of a junction. Other reparse points
    # (OneDrive folders, for one) are ordinary folders.
    assert ib._is_link(entry(tag=0xA0000003))
    assert not ib._is_link(entry(tag=0x9000601A))
    assert not ib._is_link(entry())


def test_unreadable_subfolders_are_skipped_and_counted(ib, tree, monkeypatch):
    real = os.scandir
    blocked = str(tree / "sub")

    def scandir(path="."):
        if os.fspath(path) == blocked:
            raise PermissionError(13, "Permission denied", path)
        return real(path)

    monkeypatch.setattr(ib.os, "scandir", scandir)
    result = ib._search(str(tree))
    assert result["skipped"] == 1
    assert not any(rel.startswith("sub/") for rel in _rels(result))
    blocked = str(tree)
    with pytest.raises(PermissionError):
        ib._search(str(tree))


def test_a_new_search_of_the_same_pane_stops_the_last_one(ib, monkeypatch):
    monkeypatch.setattr(ib, "_searches", ib.OrderedDict())
    first = ib._start_search("pane-1")
    other = ib._start_search("pane-2")
    second = ib._start_search("pane-1")
    assert first.is_set() and not other.is_set() and not second.is_set()
    ib._end_search("pane-1", first)  # the stopped one ending late does not drop the new one
    assert ib._searches["pane-1"] is second
    ib._end_search("pane-1", second)
    assert "pane-1" not in ib._searches and second.is_set()
    for n in range(ib._SEARCH_CLIENTS + 5):
        ib._start_search(f"many-{n}")
    assert len(ib._searches) == ib._SEARCH_CLIENTS
    anonymous = ib._start_search("")
    assert not anonymous.is_set() and "" not in ib._searches


def _search_route(ib, **query):
    response = run(ib.search_images(_Get(headers=query.pop("headers", None), **query)))
    return response.status, json.loads(response.body)


def test_search_route(ib, tree):
    status, data = _search_route(ib, path=str(tree), q="sub deep", client="pane")
    assert status == 200 and _rels(data) == ["sub/deep/d.png"] and data["stopped"] is None
    status, data = _search_route(ib, path=f'"{tree}"', min_size="0", max_size=str(MB), since="0")
    assert status == 200 and len(data["images"]) == 6  # the quotes of Windows "Copy as path" are fine
    assert _search_route(ib, path=str(tree / "missing"))[0] == 404
    assert _search_route(ib, path="") == (400, {"error": "Open a folder to search it"})
    assert _search_route(ib, path="~\x00x") == (400, {"error": "Invalid folder path"})
    for bad in ("abc", "-1", "1.5"):
        assert _search_route(ib, path=str(tree), since=bad) == (400, {"error": "Invalid search filter"})
    status, _ = _search_route(ib, path=str(tree), headers={"Sec-Fetch-Site": "cross-site"})
    assert status == 403
    assert not ib._searches  # every search finished and was forgotten


def test_search_route_answers_cancelled_when_a_newer_search_took_over(ib, tree, monkeypatch):
    def search(path, terms, stop=None, **limits):
        ib._start_search("pane")  # the pane searches again while this one runs
        return None if stop.is_set() else {"images": []}

    monkeypatch.setattr(ib, "_search", search)
    assert _search_route(ib, path=str(tree), client="pane") == (200, {"cancelled": True})


def test_search_route_reports_an_unreadable_folder(ib, tree, monkeypatch):
    def scandir(path="."):
        raise PermissionError(13, "Permission denied", path)

    monkeypatch.setattr(ib.os, "scandir", scandir)
    status, data = _search_route(ib, path=str(tree))
    assert status == 403 and data["error"].startswith("No permission to read")


# ---- the pane's side (web/image_browser.js), run with Node.js

def _pane_helpers():
    from pathlib import Path
    source = (Path(__file__).resolve().parents[1] / "web" / "image_browser.js").read_text(encoding="utf-8")
    start = source.index("// Natural order, folder by folder")
    return source[start:source.index("\nconst CSS = `", start)]


def _node(script, tz="UTC"):
    import shutil
    import subprocess
    if shutil.which("node") is None:
        pytest.skip("needs Node.js to run the frontend helpers")
    env = dict(os.environ, TZ=tz)
    result = subprocess.run(["node", "-e", _pane_helpers() + script], capture_output=True, text=True, check=True,
                            env=env)
    return json.loads(result.stdout)


def test_pane_sorts_by_name_folder_by_folder():
    names = ["sub/img10.png", "img2.png", "sub/img2.png", "a/b/c.png", "img10.png", "B.png", "a/z.png"]
    out = _node(f"""
const paths = {json.dumps(names)};
console.log(JSON.stringify(paths.slice().sort(comparePaths)));
""")
    assert out == ["B.png", "img2.png", "img10.png", "a/z.png", "a/b/c.png", "sub/img2.png", "sub/img10.png"]


def test_pane_sort_orders():
    images = [{"name": "a.png", "mtime": 5, "size": 30}, {"name": "b.png", "mtime": 9, "size": 10},
              {"name": "c.png", "mtime": 5, "size": 20}]
    out = _node(f"""
const images = {json.dumps(images)};
const order = {{}};
for (const [key, {{compare}}] of Object.entries(SORTS)) order[key] = images.slice().sort(compare).map((i) => i.name);
console.log(JSON.stringify(order));
""")
    assert out == {"name": ["a.png", "b.png", "c.png"], "newest": ["b.png", "a.png", "c.png"],
                   "oldest": ["a.png", "c.png", "b.png"], "largest": ["a.png", "c.png", "b.png"],
                   "smallest": ["b.png", "c.png", "a.png"]}


def test_pane_date_limits_use_local_midnight():
    # 15:30 UTC on 22 December 2026 is 10:30 in New York, where the day began at 05:00 UTC.
    out = _node("""
const now = Date.UTC(2026, 11, 22, 15, 30);
const keys = Object.keys(DATES);
console.log(JSON.stringify(Object.fromEntries(keys.map((k) => [k, dateLimits(k, now)]))));
""", tz="America/New_York")
    now = 1797953400  # 2026-12-22 15:30 UTC
    day = 86400
    assert out == {"any": {}, "today": {"since": 1797915600}, "week": {"since": now - 7 * day},
                   "month": {"since": now - 30 * day}, "year": {"since": 1767243600},
                   "older": {"before": now - 365 * day}}


def test_pane_search_words_and_limits():
    out = _node("""
const MBs = (n) => n * 1024 * 1024;
const img = (name, mtime, size, rel) => ({name, mtime, size, ...(rel ? {rel} : {})});
const limits = searchLimits("any", "medium");
console.log(JSON.stringify({
  words: searchWords("  Beach  TRIP\\t2024 "),
  none: searchLimits("any", "any"),
  medium: limits,
  older: searchLimits("older", "huge", Date.UTC(2026, 0, 1)),
  matches: [
    matches(img("Beach.png", 1, 0), searchWords("beach"), {}),
    matches(img("a.png", 1, 0, "Trip 2024/a.png"), searchWords("trip a"), {}),
    matches(img("a.png", 1, 0, "Trip 2024/a.png"), searchWords("trip b"), {}),
    matches(img("a.png", 1, MBs(1)), [], limits),
    matches(img("a.png", 1, MBs(5)), [], limits),
    matches(img("a.png", 100, 0), [], {since: 100}),
    matches(img("a.png", 100, 0), [], {before: 100}),
  ],
}));
""")
    mb = 1024 * 1024
    assert out["words"] == ["beach", "trip", "2024"]
    assert out["none"] == {}
    assert out["medium"] == {"min_size": mb, "max_size": 5 * mb}
    assert out["older"] == {"before": 1767225600 - 365 * 86400, "min_size": 20 * mb}
    assert out["matches"] == [True, True, False, True, False, True, False]


def test_pane_and_backend_agree_on_every_menu(ib, tmp_path):
    """The pane filters the folder's own images itself and has the backend search the
    subfolders: for the same choices both must pick the same images."""
    now = 1797953400
    day = 86400
    mb = 1024 * 1024
    files = {"new small.png": (0, 1000), "week.png": (5 * day, 2 * mb), "month.jpg": (20 * day, 6 * mb),
             "old.png": (400 * day, 25 * mb), "edge.png": (7 * day, mb), "year.jpg": (100 * day, 5 * mb)}
    for name, (age, size) in files.items():
        path = tmp_path / name
        path.write_bytes(b"\0" * size)
        os.utime(path, (now - age, now - age))
    listing = ib._scan(str(tmp_path))["images"]
    out = _node(f"""
const now = {now} * 1000;
const images = {json.dumps(listing)};
const result = {{}};
for (const d of Object.keys(DATES)) for (const s of Object.keys(FILE_SIZES)) {{
  const limits = searchLimits(d, s, now);
  result[d + "/" + s] = {{limits, names: images.filter((i) => matches(i, [], limits)).map((i) => i.name).sort()}};
}}
console.log(JSON.stringify(result));
""")
    assert len(out) == 30
    for combo, pane in out.items():
        backend = sorted(i["name"] for i in ib._search(str(tmp_path), **pane["limits"])["images"])
        assert backend == pane["names"], combo
    assert out["week/medium"]["names"] == ["edge.png", "week.png"]  # 7 days and 1 MB exactly are in
    assert out["older/huge"]["names"] == ["old.png"]


def test_pane_refresh_keeps_subfolder_picks_and_drops_missing_files():
    from test_image_browser import _frontend_function, _run_node
    import shutil
    if shutil.which("node") is None:
        pytest.skip("needs Node.js to run the frontend helper")
    opener = "async " + _frontend_function("open", "\n}\n") + "}"
    script = f"""
const el = () => ({{contains: () => false}});
const dirList = el(), list = el(), document = {{activeElement: null}}, placeFocus = () => {{}}, showPathEnd = () => {{}};
const ask = (url) => api.fetchApi(url);
let unreadable = 0;
const pathInput = {{value: ""}}, upButton = {{}};
const ROUTE = "", STORE_DIR = "";
let dir = "D:/A", parent = null, images = [], listing = [], busy = false, opening = false, requestId = 0;
let subfolders = false, searching = false, searchId = 0, limited = false;
const searches = [];
const searchSubfolders = () => searches.push(dir);
const setInfo = () => {{}}, store = () => {{}}, sortImages = () => {{}}, renderDirs = () => {{}};
const showCount = () => {{}}, renderImages = () => {{}}, updateCount = () => {{}};
const responseData = async (r) => r;
let answer;
const api = {{fetchApi: async () => answer}};
const img = (rel) => ({{name: rel.split("/").pop(), rel, path: "D:/A/" + rel}});
const selected = new Map([["D:/A/kept.png", img("kept.png")], ["D:/A/gone.png", img("gone.png")],
  ["D:/A/sub/deep.png", img("sub/deep.png")]]);
{opener}
(async () => {{
  answer = {{path: "D:/A", parent: null, dirs: [], images: [{{name: "kept.png", path: "D:/A/kept.png"}}]}};
  await open("D:/A");
  const afterRefresh = [...selected.keys()];
  const shownAfterRefresh = images.map((i) => i.name);
  subfolders = true;
  await open("D:/A");
  const searched = searches.slice();
  answer = {{path: "D:/B", parent: null, dirs: [], images: []}};
  await open("D:/B");
  console.log(JSON.stringify({{afterRefresh, shownAfterRefresh, searched, afterNewFolder: [...selected.keys()],
    searches}}));
}})();
"""
    out = _run_node(script)
    assert out["afterRefresh"] == ["D:/A/kept.png", "D:/A/sub/deep.png"]
    assert out["shownAfterRefresh"] == ["kept.png"]
    assert out["searched"] == ["D:/A"]  # with Subfolders on, opening a folder searches it
    assert out["afterNewFolder"] == []
    assert out["searches"] == ["D:/A", "D:/B"]


@pytest.mark.skipif(os.name == "nt", reason="needs names that are not valid UTF-8")
def test_search_leaves_out_names_that_are_not_utf8(ib, tmp_path):
    """The pane cannot send such a name back (encodeURIComponent throws on it), so it is counted, not listed."""
    root = os.fsencode(str(tmp_path))
    try:
        os.mkdir(root + b"/caf\xe9")
    except OSError:
        pytest.skip("this file system refuses such names")
    for name in (b"/ok.png", b"/bad\xe9.png", b"/caf\xe9/in.png"):
        with open(root + name, "wb") as f:
            f.write(b"x")
    out = ib._search(str(tmp_path))
    assert [i["rel"] for i in out["images"]] == ["ok.png"]
    assert out["unreadable"] == 2


@pytest.mark.skipif(os.name == "nt", reason="Windows folder names cannot end in a space")
def test_search_route_opens_a_folder_whose_name_ends_in_a_space(ib, tmp_path):
    folder = tmp_path / "trip "
    folder.mkdir()
    (folder / "a.png").write_bytes(b"x")
    status, data = _search_route(ib, path=str(folder))
    assert status == 200 and [i["name"] for i in data["images"]] == ["a.png"]
