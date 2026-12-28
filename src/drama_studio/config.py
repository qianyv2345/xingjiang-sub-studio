"""Persistent application configuration, template library, and project settings."""

from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path
from drama_studio.storage import atomic_bytes, write_json
from typing import Any
import uuid

from drama_studio.models import ProjectConfig, SubtitleTemplate


def default_app_data_dir() -> Path:
    """Return a stable Windows AppData (or user-home fallback) config directory.

    Preserves existing legacy ``DramaSubStudio`` directories so previously
    downloaded AI models and saved projects remain immediately available.
    """
    override = os.environ.get("DRAMA_STUDIO_HOME")
    if override:
        path = Path(override)
    elif os.name == "nt":
        base = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming"))
        legacy = base / "DramaSubStudio"
        target = base / "XingJiangSubStudio"
        target_populated = (target / "projects.json").is_file() or (target / "preferences.json").is_file()
        path = legacy if legacy.exists() and not target_populated else target
    else:
        base = Path.home() / ".config"
        legacy = base / "DramaSubStudio"
        target = base / "XingJiangSubStudio"
        target_populated = (target / "projects.json").is_file() or (target / "preferences.json").is_file()
        path = legacy if legacy.exists() and not target_populated else target
    path.mkdir(parents=True, exist_ok=True)
    return path


def default_model_cache_dir(base_dir: Path | None = None) -> Path:
    root = base_dir or default_app_data_dir()
    cache = root / "models"
    cache.mkdir(parents=True, exist_ok=True)
    return cache


def default_work_cache_dir(base_dir: Path | None = None) -> Path:
    root = base_dir or default_app_data_dir()
    cache = root / "stage_cache"
    cache.mkdir(parents=True, exist_ok=True)
    return cache


class ConfigStore:
    """Loads and saves templates, per-project settings, and global preferences."""

    def __init__(self, base_dir: Path | None = None) -> None:
        self.base_dir = base_dir or default_app_data_dir()
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.templates_path = self.base_dir / "templates.json"
        self.projects_path = self.base_dir / "projects.json"
        self.prefs_path = self.base_dir / "preferences.json"

        self.templates: list[SubtitleTemplate] = []
        self.projects: dict[str, ProjectConfig] = {}
        self.active_project_id: str = "default"
        self.preferences: dict[str, Any] = {
            "model_cache_dir": str(default_model_cache_dir(self.base_dir)),
            "work_cache_dir": str(default_work_cache_dir(self.base_dir)),
            "cache_max_size_mb": 4096,
            "default_output_dir": "",
            "last_import_dir": "",
            "window_geometry": None,
            "use_modelscope_mirror": True,
            "theme_mode": "light",
            "xiaolu_sync_enabled": True,
            "xiaolu_auto_export_push": True,
            "xiaolu_projects_root": r"D:\2233bf",
            "auto_extract_on_import": True,
        }
        self.load_all()

    def load_all(self) -> None:
        self._load_templates()
        self._load_projects()
        self._load_prefs()

    def _load_templates(self) -> None:
        builtins = [
            SubtitleTemplate.preset_portrait_9_16(),
            SubtitleTemplate.preset_landscape_16_9(),
            SubtitleTemplate.preset_english_default(),
            SubtitleTemplate.preset_english_portrait(),
        ]
        self._factory = {t.template_id: t for t in builtins}
        library = deepcopy(self._factory)
        if self.templates_path.exists():
            try:
                raw = json.loads(self.templates_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                raw = []
            if not isinstance(raw, list):
                raw = []
            for item in raw:
                try:
                    tpl = SubtitleTemplate.from_dict(item)
                except (TypeError, AttributeError, ValueError):
                    continue
                default = self._factory.get(tpl.template_id)
                if default:
                    if not tpl.is_builtin or (tpl.language, tpl.aspect_preset) != (default.language, default.aspect_preset):
                        continue
                    tpl.name = default.name
                elif tpl.is_builtin:
                    continue
                library[tpl.template_id] = tpl
        self.templates = list(library.values())

    def builtin(self, language: str, aspect: str) -> SubtitleTemplate:
        return deepcopy(next(t for t in self.templates if t.is_builtin
                             and t.language == language and t.aspect_preset == aspect))

    def for_language(self, project: ProjectConfig, language: str, aspect: str) -> SubtitleTemplate:
        tpl = project.get_template_for_language(language)
        if tpl.is_builtin and aspect in {"9:16", "16:9"} and tpl.aspect_preset != aspect:
            return self.builtin(language, aspect)
        return deepcopy(tpl)

    def save_templates(self) -> None:
        write_json(self.templates_path, [
            t.to_dict() for t in self.templates if t != self._factory.get(t.template_id)
        ])

    def add_or_update_template(self, tpl: SubtitleTemplate) -> SubtitleTemplate:
        tpl = deepcopy(tpl)
        default = self._factory.get(tpl.template_id)
        if default:
            if not tpl.is_builtin or (tpl.language, tpl.aspect_preset) != (default.language, default.aspect_preset):
                raise ValueError("内置模板的语言或画幅不匹配")
            tpl.name = default.name
        elif tpl.is_builtin:
            raise ValueError("未知内置模板")
        previous = self.templates
        existing = next((t for t in previous if t.template_id == tpl.template_id), None)
        self.templates = [tpl if t is existing else t for t in previous]
        if existing is None:
            self.templates.append(tpl)
        try:
            self.save_templates()
        except Exception:
            self.templates = previous
            raise
        if default and existing:
            # Keep explicit project overrides separate from the shared preset.
            for project in self.projects.values():
                if project.active_template == existing:
                    project.active_template = deepcopy(tpl)
                if project.active_templates_by_lang.get(tpl.language) == existing:
                    project.active_templates_by_lang[tpl.language] = deepcopy(tpl)
        return tpl

    def _sync_builtin_defaults(self, project: ProjectConfig, *, legacy: bool = False) -> None:
        # Only migrate snapshots of unmodified defaults. A project can have its own timing.
        old_layouts = {"preset_16_9": (20, 1), "preset_en_default": (26, 2),
                       "preset_en_portrait": (22, 2)}

        def resolve(tpl: SubtitleTemplate) -> SubtitleTemplate:
            default = self._factory.get(tpl.template_id)
            if not tpl.is_builtin or not default:
                return tpl
            tpl.name = default.name
            old = deepcopy(default)
            if legacy and tpl.template_id in old_layouts:
                old.max_chars_per_line, old.max_lines = old_layouts[tpl.template_id]
            if tpl == default or tpl == old:
                return self.builtin(default.language, default.aspect_preset)
            return tpl

        project.active_template = resolve(project.active_template)
        project.active_templates_by_lang = {
            lang: resolve(tpl) for lang, tpl in project.active_templates_by_lang.items()
        }

    def delete_template(self, template_id: str) -> bool:
        target = next((t for t in self.templates if t.template_id == template_id), None)
        if target is None or target.is_builtin:
            return False
        self.templates = [t for t in self.templates if t.template_id != template_id]
        self.save_templates()
        return True

    def rename_template(self, template_id: str, new_name: str) -> bool:
        target = next((t for t in self.templates if t.template_id == template_id), None)
        if target is None or target.is_builtin or not new_name.strip():
            return False
        target.name = new_name.strip()
        self.save_templates()
        return True

    def duplicate_template(self, template_id: str, new_name: str | None = None) -> SubtitleTemplate | None:
        source = next((t for t in self.templates if t.template_id == template_id), None)
        if source is None:
            return None
        copy_name = new_name or f"{source.name} - 副本"
        cloned = source.clone(new_name=copy_name)
        self.templates.append(cloned)
        self.save_templates()
        return cloned

    def _load_projects(self) -> None:
        self.projects = {}
        if self.projects_path.exists():
            try:
                raw = json.loads(self.projects_path.read_text(encoding="utf-8"))
                self.active_project_id = raw.get("active_project_id", "default")
                for pid, pdata in raw.get("projects", {}).items():
                    self.projects[pid] = ProjectConfig.from_dict(pdata)
                    self._sync_builtin_defaults(self.projects[pid], legacy="template_layout_version" not in raw)
            except Exception:
                self.projects = {}
        if "default" not in self.projects:
            self.projects["default"] = ProjectConfig(
                project_id="default",
                project_name="默认短剧项目",
            )
            self._sync_builtin_defaults(self.projects["default"])
        if self.active_project_id not in self.projects:
            self.active_project_id = "default"

    def save_projects(self) -> None:
        payload = {
            "template_layout_version": 2,
            "active_project_id": self.active_project_id,
            "projects": {pid: proj.to_dict() for pid, proj in self.projects.items()},
        }
        write_json(self.projects_path, payload)

    def get_active_project(self) -> ProjectConfig:
        return self.projects[self.active_project_id]

    def create_project(self, name: str) -> ProjectConfig:
        pid = f"proj_{uuid.uuid4().hex[:8]}"
        proj = ProjectConfig(project_id=pid, project_name=name.strip() or "未命名项目")
        self._sync_builtin_defaults(proj)
        self.projects[pid] = proj
        self.active_project_id = pid
        self.save_projects()
        return proj

    def switch_project(self, project_id: str) -> ProjectConfig:
        if project_id in self.projects:
            self.active_project_id = project_id
            self.save_projects()
        return self.projects[self.active_project_id]

    def get_or_create_project_by_name(
        self,
        name: str,
        *,
        workspace_dir: str = "",
        resolve_id: str = "",
    ) -> tuple[ProjectConfig, bool]:
        """Find a project matching Resolve/display name, or create and activate a new one."""
        clean = name.strip() or "未命名项目"
        norm = clean.lower()
        project = next((p for p in self.projects.values() if resolve_id and p.resolve_project_id == resolve_id), None)
        if project is None:
            project = next((p for p in self.projects.values()
                            if norm in (p.resolve_project_name.lower(), p.project_name.lower())
                            and not resolve_id and not p.resolve_project_id), None)
        if project is not None:
            project.resolve_project_name = clean
            if resolve_id:
                project.resolve_project_id = resolve_id
            if workspace_dir and not project.workspace_dir:
                project.workspace_dir = workspace_dir
            self.active_project_id = project.project_id
            self.save_projects()
            return project, False
        proj = self.create_project(clean)
        proj.resolve_project_name = clean
        proj.resolve_project_id = resolve_id
        if workspace_dir:
            proj.workspace_dir = workspace_dir
        self.save_projects()
        return proj, True

    def project_scripts_dir(self, project_id: str) -> Path:
        d = self.base_dir / "project_scripts" / project_id
        d.mkdir(parents=True, exist_ok=True)
        return d

    def project_episodes_dir(self, project_id: str) -> Path:
        proj = self.projects.get(project_id)
        if proj and proj.extracted_scripts_dir:
            d = Path(proj.extracted_scripts_dir)
            d.mkdir(parents=True, exist_ok=True)
            return d
        d = self.project_scripts_dir(project_id) / "episodes"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def current_master_script(self, project):
        source = Path(project.master_script_source) if project.master_script_source else None
        if source and source.is_file():
            return str(source)
        return project.master_script_saved_path or ""

    def save_project_master_script(self, project_id: str, source_path: str | Path) -> Path:
        """Persist a local copy of a project's master .docx script for automatic reuse."""
        src = Path(source_path)
        if not src.is_file():
            raise FileNotFoundError(f"剧本文件不存在：{src}")
        proj = self.projects[project_id]
        scripts_dir = self.project_scripts_dir(project_id)
        dest = scripts_dir / src.name
        if src.resolve() != dest.resolve():
            atomic_bytes(dest, src.read_bytes())
        proj.master_script_library = []
        proj.master_script_source = str(src)
        proj.master_script_saved_path = str(dest)
        if not proj.extracted_scripts_dir:
            proj.extracted_scripts_dir = str(scripts_dir / "episodes")
        self.save_projects()
        return dest

    def save_master_library(self, project_id, paths):
        """A single import replaces the active master. A multi-selection binds by unambiguous episode."""
        import hashlib
        paths = list(dict.fromkeys(Path(path).resolve() for path in paths))
        if len(paths) == 1:
            return self.save_project_master_script(project_id, paths[0])
        project = self.projects[project_id]
        folder = self.project_scripts_dir(project_id)
        entries = []
        for path in paths:
            key = hashlib.sha256(str(path).encode("utf-8")).hexdigest()[:16]
            dest = folder / "library" / key / path.name
            atomic_bytes(dest, path.read_bytes())
            entries.append({"source": str(path), "copy": str(dest)})
        project.master_script_source = entries[0]["source"]
        project.master_script_saved_path = entries[0]["copy"]
        project.master_script_library = entries
        if not project.extracted_scripts_dir:
            project.extracted_scripts_dir = str(folder / "episodes")
        self.save_projects()
        return Path(entries[0]["copy"])

    def project_master_paths(self, project):
        if not project.master_script_library:
            source = self.current_master_script(project)
            return [source] if source else []
        return [entry["source"] if Path(entry["source"]).is_file() else entry["copy"]
                for entry in project.master_script_library]

    def delete_project(self, project_id: str) -> bool:
        if project_id == "default" or project_id not in self.projects:
            return False
        del self.projects[project_id]
        if self.active_project_id == project_id:
            self.active_project_id = "default"
        self.save_projects()
        return True

    def _load_prefs(self) -> None:
        if self.prefs_path.exists():
            try:
                raw = json.loads(self.prefs_path.read_text(encoding="utf-8"))
                self.preferences.update(raw)
            except Exception:
                pass
        Path(self.preferences["model_cache_dir"]).mkdir(parents=True, exist_ok=True)
        Path(self.preferences["work_cache_dir"]).mkdir(parents=True, exist_ok=True)

    def save_prefs(self) -> None:
        write_json(self.prefs_path, self.preferences)
