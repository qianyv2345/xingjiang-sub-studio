"""Comprehensive tests for zero-dep .docx extraction, range splitting, pairing, and Xiaolu bridge."""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import threading
import zipfile

from drama_studio.bridge.xiaolu_bridge import (
    XingJiangBridgeServer,
    discover_project_workspace_and_script,
    notify_xiaolu_outputs,
    resolve_output_directory,
)
from drama_studio.config import ConfigStore
from drama_studio.media.pairing import (
    assign_script_files_to_tasks,
    extract_episode_number,
    pair_media_files,
)
from drama_studio.nlp.docx_reader import read_docx_lines
from drama_studio.nlp.script_extractor import export_extracted_episodes, extract_script_episodes
from drama_studio.nlp.script_io import parse_dialogue_script


def _make_docx(path: Path, paragraphs: list[str]) -> Path:
    """Create a valid minimal .docx archive containing the given paragraphs."""
    def _esc(s: str) -> str:
        return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    p_xml = "".join(
        f"<w:p><w:r><w:t>{_esc(line)}</w:t></w:r></w:p>" for line in paragraphs
    )
    doc_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body>{p_xml}</w:body></w:document>"
    )
    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/word/document.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
        "</Types>"
    )
    rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
        'Target="word/document.xml"/>'
        "</Relationships>"
    )
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", rels)
        zf.writestr("word/document.xml", doc_xml)
    return path


def test_docx_ep146_exact_codex_parity(tmp_path: Path) -> None:
    lines = [
        "故事大纲：盛京风云变幻……",
        "人物小传：温云晚、宋砚舟",
        "**第145集**",
        "温云晚：上一集的台词。",
        "**第146集**",
        "**146-1 日/内 盛京·蔺家金玉行后院**",
        "**人物：温云晚、宋砚舟**",
        "△温云晚和宋砚舟将东西放到后院的石桌上。",
        "温云晚：你买这么多东西，是不是把自己攒的银子都花光了？",
        "宋砚舟：没有。",
        "温云晚：还骗我。",
        "宋砚舟：真的没有。",
        "温云晚：好看吗？",
        "宋砚舟：好看。",
        "温云晚：你怎么什么都说好看？",
        "宋砚舟：因为是你戴。",
        "温云晚：宋砚舟。",
        "宋砚舟：嗯？",
        "温云晚：我真的很想你。",
        "宋砚舟：我也是。",
        "温云晚 OS：早知道见面能亲上，我就该早点来盛京。",
        "宋砚舟 OS：还不够。",
        "温云晚：看什么？",
        "宋砚舟：好看。",
        "温云晚：（得意）那当然。",
        "温云晚：宋砚舟。",
        "宋砚舟：嗯。",
        "温云晚：我还想亲。",
        "温云晚：走，我饿了。",
    ]
    docx_path = _make_docx(tmp_path / "清冷权臣.docx", lines)
    res = extract_script_episodes(docx_path, language="auto", start_episode=146, end_episode=146)

    assert res.detected_format == "domestic"
    assert res.output_language == "zh"
    assert res.available_episodes == [145, 146]
    assert list(res.episodes.keys()) == [146]
    ep146 = res.episodes[146]
    assert len(ep146.lines) == 21
    assert ep146.lines[0] == "你买这么多东西，是不是把自己攒的银子都花光了？"
    assert "早知道见面能亲上，我就该早点来盛京。" in ep146.lines
    assert "还不够。" in ep146.lines
    assert "那当然。" in ep146.lines
    assert "走，我饿了。" == ep146.lines[-1]

    out_dir = tmp_path / "out"
    written = export_extracted_episodes(res, out_dir)
    assert list(written.keys()) == [146]
    md_text = written[146].read_text(encoding="utf-8")
    assert "\r\n" not in md_text
    assert "\n\n那当然。\n\n" in md_text


def test_docx_type_b_props_merged_turns_pinyin_and_punct(tmp_path: Path) -> None:
    lines = [
        "第35集",
        "35-1 皇宫·夜·内",
        "【镜头拉开：沈明姝一手叉腰，单手抚心。】",
        "【镜头一转，萧承砚面无表情拿着鸭子糖画。",
        "系统VO：【恭喜宿主触发隐藏剧情！】",
        "沈明姝：？",
        "萧承砚：“……”",
        "牌子：钦差大臣府",
        "封面：《盛京秘闻》",
        "墓碑：先考之墓",
        "“铛——！”",
        "Q版沈明姝（捂嘴偷笑）：真有猲（hè）狙（jū）！",
        "【萧承砚闻讯赶来】萧承砚（拱手）：儿臣见过母妃。 老太妃：好，好。",
        "【老人：王爷！救命啊！",
        "第36集",
        "萧承砚：别乱跑。",
    ]
    docx_path = _make_docx(tmp_path / "重生.docx", lines)
    res = extract_script_episodes(docx_path, language="zh", episodes={35})
    assert list(res.episodes.keys()) == [35]
    ep35 = res.episodes[35].lines
    assert ep35 == [
        "恭喜宿主触发隐藏剧情！",
        "真有猲狙！",
        "儿臣见过母妃。",
        "好，好。",
        "王爷！救命啊！",
    ]


def test_bilingual_overseas_en_extraction_and_audit(tmp_path: Path) -> None:
    lines = [
        "第一集（中文）字数：500",
        "1-1 街角 夜 外",
        "【特效：虚影无声溃散成烟】",
        "RODRIGUES — PRESIDENT OF DAWN ACADEMY",
        "字幕：一个月前",
        "A Month Ago",
        "△屏幕：最终读数：0。",
        "△快切：林羽缓缓抬头。",
        "Perla（眼珠一转，OS）：等我赚够1000万！",
        "Perla (eyes rolling, OS): Yes! (picking up another product) Hit ten million!",
        "迭戈：（讥诮）可你怀里那个……",
        "But that secondhand trash in your arms?",
        "塞巴斯蒂安：三千？三百？",
        "$3,000? $300?",
        "Leandro因为你在俱乐部做的事，已经撤资了。",
        "——以上为免费集，第二集开始付费——",
        "第2集",
        "林羽（OS）：开始了。",
        "Lin Yu (OS): It begins.",
    ]
    docx_path = _make_docx(tmp_path / "海外双语.docx", lines)
    res_auto = extract_script_episodes(docx_path, language="auto")
    assert res_auto.detected_format == "bilingual"
    assert res_auto.output_language == "en"
    assert res_auto.episodes[1].lines == [
        "Yes! Hit ten million!",
        "But that secondhand trash in your arms?",
        "$3,000? $300?",
    ]
    assert res_auto.episodes[2].lines == ["It begins."]
    assert any("漏标冒号或漏翻" in w for w in res_auto.warnings)

    res_zh = extract_script_episodes(docx_path, language="zh", start_episode=2, end_episode=2)
    assert res_zh.episodes[2].lines == ["开始了。"]


def test_script_io_reads_docx_directly(tmp_path: Path) -> None:
    docx_path = _make_docx(
        tmp_path / "ep53.docx",
        ["第53集", "△说明行", "温云晚：快走吧！", "宋砚舟：（轻笑）好。"],
    )
    assert len(read_docx_lines(docx_path)) == 4
    doc = parse_dialogue_script(docx_path)
    assert [t.spoken_text for t in doc.turns] == ["快走吧", "好"]


def test_gui_auto_extract_project_persistence_and_handoff(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from drama_studio.gui.main_window import MainWindow
    from drama_studio.gui.widgets.script_extract_dialog import ScriptExtractDialog

    app = QApplication.instance() or QApplication([])
    store = ConfigStore(base_dir=tmp_path / "appcfg")
    win = MainWindow(store, enable_bridge=False)
    try:
        proj_dir = tmp_path / "清冷权臣好好亲"
        rough_dir = proj_dir / "粗剪"
        rough_dir.mkdir(parents=True)
        for ep in (53, 54):
            (rough_dir / f"{ep}.mp4").write_bytes(b"0")
        _make_docx(
            proj_dir / "清冷权臣好好亲.docx",
            [
                "第52集",
                "温云晚：跳过第52集。",
                "第53集",
                "温云晚：第53集台词。",
                "第54集",
                "宋砚舟：第54集台词。",
            ],
        )

        # Simulate handoff from 小鹿 (creates project, auto-finds docx, imports rough cuts, auto-extracts 53 & 54)
        win._on_xiaolu_handoff(
            {
                "projectName": "清冷权臣好好亲",
                "projectId": "p-146",
                "workspaceDir": str(proj_dir),
                "roughCutDir": str(rough_dir),
                "aspectHint": "9:16",
                "files": [str(rough_dir / "53.mp4"), str(rough_dir / "54.mp4")],
                "autoStart": False,
            }
        )
        assert store.get_active_project().project_name == "清冷权臣好好亲"
        assert store.get_active_project().resolve_project_id == "p-146"
        assert Path(store.get_active_project().master_script_saved_path).is_file()
        assert len(win.tasks) == 2
        assert all(Path(t.script_path).is_file() for t in win.tasks)
        assert "第53集台词。" in Path(win.tasks[0].script_path).read_text(encoding="utf-8")
        assert "第54集台词。" in Path(win.tasks[1].script_path).read_text(encoding="utf-8")
        # Only requested episodes 53 & 54 were extracted, NOT 52
        ep_dir = store.project_episodes_dir(store.get_active_project().project_id)
        assert not (ep_dir / "第52集.md").exists()

        # Verify ScriptExtractDialog initializes cleanly on saved master script and previews queue range
        dlg = ScriptExtractDialog(store, win.tasks, win)
        assert dlg.ep_list.count() == 2
        assert "第53集台词。" in dlg.preview_edit.toPlainText()
        dlg.close()
        app.processEvents()
    finally:
        from PySide6.QtCore import QEvent

        for worker in list(win._probe_workers):
            assert worker.wait(5000)
        app.processEvents()
        assert win.close()
        win.deleteLater()
        app.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def test_pairing_and_config_store_persistence(tmp_path: Path) -> None:
    rough_dir = tmp_path / "清冷权臣好好亲" / "粗剪"
    rough_dir.mkdir(parents=True)
    for num in ("53.mp4", "54集.mp4", "ep61_cut.mp4"):
        (rough_dir / num).write_bytes(b"0")

    tasks, _ = pair_media_files([str(rough_dir)])
    assert [extract_episode_number(Path(t.video_path).stem) for t in tasks] == [53, 54, 61]

    scripts_dir = tmp_path / "scripts"
    scripts_dir.mkdir()
    for ep in (53, 54, 61):
        (scripts_dir / f"第{ep}集.md").write_text("台词\n", encoding="utf-8")

    matched = assign_script_files_to_tasks(tasks, [str(scripts_dir / f"第{ep}集.md") for ep in (53, 54, 61)])
    assert matched == 3
    assert all(t.script_path.endswith(f"第{ep}集.md") for t, ep in zip(tasks, (53, 54, 61)))

    # Project master script persistence & Resolve name lookup across store reload
    store = ConfigStore(base_dir=tmp_path / "cfg")
    proj, created = store.get_or_create_project_by_name("清冷权臣好好亲", workspace_dir=str(tmp_path / "清冷权臣好好亲"))
    assert created is True
    master_src = _make_docx(tmp_path / "master.docx", ["第1集", "A：你好"])
    saved_copy = store.save_project_master_script(proj.project_id, master_src)
    assert saved_copy.is_file()

    reloaded = ConfigStore(base_dir=tmp_path / "cfg")
    proj2, created2 = reloaded.get_or_create_project_by_name("清冷权臣好好亲")
    assert created2 is False
    assert proj2.project_id == proj.project_id
    assert proj2.master_script_saved_path == str(saved_copy)


def test_same_name_resolve_projects_do_not_share_state_or_output(tmp_path: Path) -> None:
    store = ConfigStore(base_dir=tmp_path / "cfg")
    standalone, _ = store.get_or_create_project_by_name("同名短剧")
    previous, _ = store.get_or_create_project_by_name("同名短剧", resolve_id="old")
    current, _ = store.get_or_create_project_by_name("同名短剧", resolve_id="new")
    renamed, created = store.get_or_create_project_by_name("改名短剧", resolve_id="new")
    assert len({standalone.project_id, previous.project_id, current.project_id}) == 3
    assert not created and renamed.project_id == current.project_id
    base = tmp_path / "智能修正输出"
    assert resolve_output_directory(base, "") == base
    assert resolve_output_directory(base, "old") != resolve_output_directory(base, "new")
    assert resolve_output_directory(base, "new").name == (
        "resolve-11507a0e2f5e69d5dfa40a62a1bd7b6ee57e6bcd85c67c9b8431b36fff21c437"
    )


def test_bridge_discovery_and_optional_http_handoff(tmp_path: Path) -> None:
    proj_dir = tmp_path / "山海经之万物归藏"
    proj_dir.mkdir()
    (proj_dir / "~$temp.docx").write_bytes(b"bad")
    (proj_dir / "山海经之万物归藏-接戏表（制作版）.docx").write_bytes(b"sheet")
    real_docx = _make_docx(proj_dir / "山海经之万物归藏.docx", ["第一集", "主角：出发"])

    ws, found = discover_project_workspace_and_script("山海经之万物归藏", projects_root=tmp_path)
    assert ws == str(proj_dir)
    assert found == str(real_docx)

    # Graceful offline fallback when Xiaolu isn't running
    ok_off, msg_off = notify_xiaolu_outputs(
        project_name="山海经之万物归藏",
        project_id="resolve-example",
        output_dir=str(tmp_path),
        files=[str(real_docx)],
        port=59991,
        timeout_sec=0.2,
    )
    assert ok_off is False
    assert "未开启" in msg_off or "同步" in msg_off

    # Live mock Xiaolu HTTP receiver test
    received: list[dict] = []

    class _MockXiaolu(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_POST(self) -> None:  # noqa: N802
            n = int(self.headers.get("Content-Length", "0"))
            received.append(json.loads(self.rfile.read(n).decode("utf-8")))
            body = json.dumps({"ok": True, "message": "已导入 2 个文件"}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    mock_srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockXiaolu)
    threading.Thread(target=mock_srv.serve_forever, daemon=True).start()
    try:
        port = mock_srv.server_address[1]
        assert not notify_xiaolu_outputs(project_name="山海经之万物归藏", output_dir=str(tmp_path),
                                         files=["a.wav"], port=port)[0]
        assert not received
        ok_on, msg_on = notify_xiaolu_outputs(
            project_name="山海经之万物归藏",
            project_id="resolve-example",
            output_dir=str(tmp_path),
            files=["a.wav", "a.srt"],
            port=port,
        )
        assert ok_on is True
        assert "已导入" in msg_on
        assert received[0]["projectName"] == "山海经之万物归藏"
        assert received[0]["projectId"] == "resolve-example"
        assert received[0]["files"] == ["a.wav", "a.srt"]
    finally:
        mock_srv.shutdown()
        mock_srv.server_close()

    # XingJiangBridgeServer round-trip
    got_handoff: list[dict] = []
    srv = XingJiangBridgeServer(
        on_handoff=got_handoff.append,
        get_status=lambda: {"activeProject": "山海经之万物归藏"},
        bridge_file=tmp_path / "bridge.json",
    )
    xj_port = srv.start()
    try:
        assert xj_port > 0
        assert (tmp_path / "bridge.json").is_file()
        import urllib.request

        req = urllib.request.Request(
            f"http://127.0.0.1:{xj_port}/api/handoff",
            data=json.dumps({"projectName": "山海经之万物归藏", "aspectHint": "9:16"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=2.0) as resp:
            assert json.loads(resp.read().decode("utf-8"))["ok"] is True
        assert got_handoff and got_handoff[0]["aspectHint"] == "9:16"
    finally:
        srv.stop()
        assert not (tmp_path / "bridge.json").exists()


def test_default_app_data_dir_keeps_legacy_dramasubstudio(tmp_path: Path, monkeypatch) -> None:
    """Creating XingJiangSubStudio/bridge.json or empty folders must never orphan legacy DramaSubStudio models/projects."""
    from drama_studio.config import default_app_data_dir

    monkeypatch.delenv("DRAMA_STUDIO_HOME", raising=False)
    monkeypatch.setenv("APPDATA", str(tmp_path))
    legacy = tmp_path / "DramaSubStudio"
    legacy.mkdir()
    (legacy / "projects.json").write_text("{}", encoding="utf-8")
    target = tmp_path / "XingJiangSubStudio"
    target.mkdir()
    assert default_app_data_dir() == legacy
