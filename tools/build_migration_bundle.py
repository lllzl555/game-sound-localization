"""Copy the complete worktree and exact Windows Python into a new folder.

Does not rewrite raw audio, research JSON, source snapshots or frozen seals.
Only the three root CMD launchers get portable replacements; their originals
are archived and included in the source-copy manifest.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import html
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def copy_tree(source, destination, label):
    rows=[]
    for base, dirs, files in os.walk(source, followlinks=False):
        for name in dirs + files:
            p=Path(base)/name
            if p.is_symlink() or getattr(p.stat(follow_symlinks=False), 'st_file_attributes', 0) & 1024:
                raise ValueError('Refusing unresolved reparse point: ' + str(p))
        for name in sorted(files):
            path=Path(base)/name; relative=path.relative_to(source)
            target=destination/relative; target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path,target)
            before=digest(path); after=digest(target)
            if before != after: raise ValueError('Copy mismatch: '+str(path))
            rows.append(dict(source_relative=relative.as_posix(), bundle_relative=relative.as_posix(),
                             bytes=path.stat().st_size, sha256=after))
            if len(rows)%1000==0: print(f'{label}: {len(rows)} files copied and hashed',flush=True)
    return rows


def indexes(root):
    folder=root/'_migration'
    lines=['# 全部研究结果索引','', '保留完成、失败、部分输出及待检验胶囊；目录存在不等于实验成功。', '',
           '[离线报告总入口](OPEN_RESULTS.html) · [研究交接说明](../PROJECT_MIGRATION.md)', '',
           '| 分析目录 | 发现的入口文件 |','| --- | --- |']
    catalog=[]
    for directory in sorted((root/'analysis').iterdir()):
        if not directory.is_dir():continue
        names=[n for n in ['failure.json','results.json','summary.json','report.html','verification.json',
            'protocol.json','integrity.json','per_recording.json','checks.json'] if (directory/n).exists()]
        links=' · '.join(f'[{name}](../analysis/{directory.name}/{name})' for name in names) or '详见目录内文件'
        lines.append(f'| [{directory.name}](../analysis/{directory.name}/) | {links} |')
        catalog.append(dict(directory=directory.name,entry_files=names,files=sum(p.is_file() for p in directory.rglob('*'))))
    lines+=['','## analysis根目录清单','']
    lines += [f'- [{p.name}](../analysis/{p.name})' for p in sorted((root/'analysis').iterdir()) if p.is_file()]
    lines+=['','## 原1.0冻结结果','', '[冻结分析目录](../releases/v1.0.0/analysis/)；所有文件和原清单保持原字节。']
    (folder/'RESULTS_INDEX.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    write_json(folder/'results_catalog.json',catalog)
    lines=['# 全部当前原始录音','', '原备注不自动等于真值。修正依据见交接说明和data注释账本。', '',
           '| 会话 | 原始备注 | 完整标记 | 文件 |','| --- | --- | --- | --- |']
    sessions=[]
    for path in sorted((root/'recordings').glob('*/session.json')):
        data=json.loads(path.read_text(encoding='utf-8-sig'));note=str(data.get('settings',{}).get('notes',''))
        session=path.parent.name
        lines.append(f"| {session} | {note.replace('|','/').replace(chr(10),' ')} | {data.get('complete')} | [WAV](../recordings/{session}/audio.wav) · [会话](../recordings/{session}/session.json) · [包索引](../recordings/{session}/packets.jsonl) |")
        sessions.append(dict(session=session,note=note,complete=data.get('complete')))
    (folder/'RECORDINGS_INDEX.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    write_json(folder/'recordings_catalog.json',sessions)
    reports=[]
    for parent in ['analysis','releases/v1.0.0/analysis']:
        for path in sorted((root/parent).rglob('*.html')):
            relative=path.relative_to(root).as_posix()
            reports.append(f'<li><a href="../{quote(relative)}">{html.escape(relative)}</a></li>')
    (folder/'OPEN_RESULTS.html').write_text('<!doctype html><meta charset="utf-8"><title>项目离线结果</title>'
        '<style>body{font:16px sans-serif;margin:32px;line-height:1.7}input{padding:10px;width:70%}li{margin:8px 0}</style>'
        '<h1>全部离线HTML报告</h1><p>当前和冻结1.0结果。原始文件与历史路径文字未改写。</p>'
        '<input placeholder="输入目录名筛选" oninput="document.querySelectorAll(\'li\').forEach(e=>e.hidden=!e.textContent.toLowerCase().includes(this.value.toLowerCase()))">'
        '<ul>'+''.join(reports)+'</ul>',encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(); destination=args.output.resolve()
    if destination==ROOT or destination.is_relative_to(ROOT) or ROOT.is_relative_to(destination):
        raise ValueError('Bundle must be a separate folder, outside the source tree')
    destination.mkdir(parents=True,exist_ok=False)
    source_rows=copy_tree(ROOT,destination,'project')
    runtime=Path(sys.base_prefix).resolve()
    runtime_rows=copy_tree(runtime,destination/'runtime/python','python')
    for row in runtime_rows: row['bundle_relative']='runtime/python/'+row['bundle_relative']
    metadata=destination/'_migration'; metadata.mkdir()
    shortcut=Path.home()/'Desktop/游戏声音采集器.lnk'
    external=[]
    if shortcut.is_file():
        target=metadata/'external/游戏声音采集器_原桌面快捷方式.lnk'
        target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(shortcut,target)
        external.append(dict(original=str(shortcut),bundle_relative=target.relative_to(destination).as_posix(),
                             sha256=digest(target),purpose='Archived shortcut only; use the portable root launchers.'))
    write_json(metadata/'EXTERNAL_FILES.json',external)
    write_json(metadata/'relocation.json',dict(original_project_roots=[str(ROOT),str(destination)],
        behavior='Read-time JSON path prefixes only; original file bytes and sealed hashes are unchanged.'))
    launchers={
        '启动采集器.cmd':'start "" "%~dp0runtime\\python\\pythonw.exe" -I "%~dp0portability\\gui_bootstrap.py"',
        '启动方位分析器.cmd':'start "" "%~dp0runtime\\python\\pythonw.exe" -I "%~dp0portability\\gui_bootstrap.py" localize-gui',
        '启动采集器_管理员.cmd':'call "%~dp0python_project.cmd" portability\\admin_launch.py\r\nif errorlevel 1 pause'}
    for name, command in launchers.items():
        original=metadata/'original_launchers'/name;original.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(destination/name,original)
        row=next(r for r in source_rows if r['source_relative']==name)
        row['bundle_relative']=original.relative_to(destination).as_posix()
        (destination/name).write_bytes(('@echo off\r\nsetlocal\r\ncd /d "%~dp0"\r\n'+command+'\r\n').encode('utf-8'))
    packages=json.loads(subprocess.check_output([sys.executable,'-m','pip','list','--format=json'],encoding='utf-8'))
    write_json(metadata/'environment.json',dict(python=sys.version,python_base_original=str(runtime),
        platform=sys.platform, packages=packages, interpreter='runtime/python/python.exe',
        dependency_path='.venv/Lib/site-packages', old_venv_executables='archived only; use python_project.cmd'))
    (metadata/'requirements-exact.txt').write_text(''.join(f"{p['name']}=={p['version']}\n" for p in packages),encoding='utf-8')
    indexes(destination)
    write_json(metadata/'SOURCE_COPY_MANIFEST.json',dict(created_at=datetime.now(timezone.utc).isoformat(),
        original_project_root=str(ROOT),original_python_root=str(runtime),
        project_files=source_rows,python_files=runtime_rows,
        source_files_are_preserved=True,launcher_replacements=list(launchers)))
    print(json.dumps(dict(destination=str(destination),project_files=len(source_rows),python_files=len(runtime_rows),
        total_copied_bytes=sum(r['bytes'] for r in source_rows+runtime_rows)),ensure_ascii=False),flush=True)


if __name__=='__main__': main()
