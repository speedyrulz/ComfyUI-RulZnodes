"""The Image Browser's search together with the limits for other devices (1.36.1) and the pane's texts (1.36.2)."""
import os

import pytest

from conftest import load
from test_audit_1230_browser import _run, needs_node
from test_image_browser import _elsewhere, _Request, _status, places  # noqa: F401  (places is a fixture)


def _search(monkeypatch, mod, request):
    return _status(monkeypatch, mod, mod.search_images, request)


# ---- the server: a search reaches no further than the folder list
def test_another_device_cannot_search_outside_its_folders(places, monkeypatch):  # noqa: F811
    mod = load("image_browser")
    outside = [places["private"], places["like"], os.path.join(places["input"], "..", "private"), "~", "/",
               f'"{places["private"]}"', os.path.dirname(places["input"])]
    for path in outside:
        status, body = _search(monkeypatch, mod, _elsewhere(query={"path": path}))
        assert status == 403 and "RULZ_IMAGE_BROWSER_FOLDERS" in body["error"], path
        assert "images" not in body
    status, body = _search(monkeypatch, mod, _elsewhere(query={"path": places["input"], "q": "INPUT"}))
    assert status == 200 and [i["name"] for i in body["images"]] == ["input.png"]


def test_a_refused_search_never_looks_at_the_path(places, monkeypatch):  # noqa: F811
    """A network path would otherwise make Windows log in to the server it names."""
    mod = load("image_browser")
    folders = mod._allowed_folders(_elsewhere())

    def touched(path, *args):
        raise AssertionError(f"looked at {path}")

    for name in ("isdir", "isfile", "exists"):
        monkeypatch.setattr(os.path, name, touched)
    monkeypatch.setattr(os, "scandir", touched)
    with pytest.raises(PermissionError):
        mod._search_typed(places["private"], places["private"], [], folders=folders)


def test_the_setting_and_this_pc_open_more_folders_to_the_search(places, monkeypatch):  # noqa: F811
    mod = load("image_browser")
    query = {"path": places["private"]}
    assert _search(monkeypatch, mod, _Request(query=query))[0] == 200
    monkeypatch.setenv("RULZ_IMAGE_BROWSER_FOLDERS", places["private"])
    assert _search(monkeypatch, mod, _elsewhere(query=query))[0] == 200


def test_the_search_and_the_folder_list_say_the_same_about_a_bad_folder(places, monkeypatch):  # noqa: F811
    mod = load("image_browser")
    query = {"path": os.path.join(places["private"], "missing")}
    answers = [_status(monkeypatch, mod, route, _Request(query=query)) for route in (mod.list_directory, mod.search_images)]
    assert answers[0] == answers[1] and answers[0][0] == 404 and answers[0][1]["error"].endswith("Check the path.")


# ---- the pane
SEARCH = r"""
const found = (names, more = {}) => ({ images: names.map((n) => ({ name: n.split("/").pop(), rel: n, path: `D:/a/${n}`, mtime: 1, size: 1 })),
  stopped: null, folders: 2, skipped: 0, unreadable: 0, max_results: 2000, seconds: 10, ...more });
let answer = found([]);
const listed = api.fetchApi;
api.fetchApi = async (url, options) => (url.includes("/search?") ? { ok: true, status: 200, json: async () => answer } : listed(url, options));
const everywhere = async (on) => { subfoldersBox.checked = on; subfoldersBox.onchange(); await wait(); };
"""


@needs_node
def test_the_list_of_drives_does_not_keep_the_message_of_the_last_search(tmp_path):
    out = _run(tmp_path, SEARCH + r"""
folders["D:/a"] = folderWith("D:/a");
folders[""] = folderWith("", [], ["C:\\"], null);
await open("D:/a");
await everywhere(true);
const before = [list.textContent, info.textContent];
await open("");
const drives = [list.textContent, info.textContent];
folders[""] = folderWith("", [], ["D:/in"], null, { limited: true });
await open("");
console.log(JSON.stringify({ before, drives, limited: info.textContent }));
""")
    assert out["before"] == ["No images here or in the subfolders. Press Up, or type another path.", "0 images in 2 folders"]
    assert out["drives"] == ["", "Pick a drive"]
    assert out["limited"] == "Pick a folder. Other folders open only on the PC that runs ComfyUI."


@needs_node
def test_a_search_that_stopped_early_does_not_say_that_nothing_matches(tmp_path):
    out = _run(tmp_path, SEARCH + r"""
folders["D:/a"] = folderWith("D:/a", ["1.png"]);
await open("D:/a");
searchInput.value = "zzz"; searchInput.fire("keydown", { key: "Enter" });
const here = list.textContent;
await everywhere(true);
const all = list.textContent;
answer = found([], { stopped: "time" });
searchInput.fire("keydown", { key: "Enter" }); await wait();
console.log(JSON.stringify({ here, all, stopped: [list.textContent, info.textContent] }));
""")
    assert out["here"] == "No images in this folder match the search.Clear search"
    assert out["all"] == "No images here or in the subfolders match the search.Clear search"
    assert out["stopped"] == ["No images found before the search stopped.Clear search",
                              "Stopped after 10 s with 0 found. Narrow the search or open a subfolder."]


@needs_node
def test_hidden_picks_are_counted_in_the_line_that_keeps_its_place(tmp_path):
    """The counter keeps its height, so the button under it does not move while someone types a search."""
    out = _run(tmp_path, SEARCH + r"""
folders["D:/a"] = folderWith("D:/a", ["cat.png", "dog.png", "owl.png"]);
await open("D:/a");
const seen = [];
const look = () => seen.push([count.textContent, reason.textContent, loadButton.disabled]);
look();
choose(2); look();
const search = (text) => { searchInput.value = text; searchInput.fire("keydown", { key: "Enter" }); };
search("dog"); look();
search("owl"); look();
pick("LoadImageBatchSimple"); look();
pick("batch"); search(""); look();
console.log(JSON.stringify(seen));
""")
    assert out == [["0selected", "Select images first.", True], ["2selected", "", False],
                   ["2selected", "1 not shown", False], ["2selected", "2 not shown", False],
                   ["2selected", "", False], ["2selected", "", False]]
