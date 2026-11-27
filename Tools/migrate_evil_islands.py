"""Apply or verify the prepared Evil Islands migration for this MyGame0 snapshot."""

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import tempfile


def safe_path(root, relative):
    parts = PurePosixPath(relative)
    if parts.is_absolute() or not parts.parts or '..' in parts.parts or '\\' in relative or ':' in relative:
        raise ValueError(f'Invalid relative path: {relative}')
    target = root.joinpath(*parts.parts)
    if not target.resolve().is_relative_to(root):
        raise ValueError(f'Path escapes {root}: {relative}')
    return target


def checksum(file):
    if not file.is_file():
        return None
    with file.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def copy_verified(source, destination, expected):
    if checksum(source) != expected:
        raise RuntimeError(f'Source changed: {source}')
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise RuntimeError(f'Target already exists: {destination}')
    shutil.copy2(source, destination)
    if checksum(destination) != expected:
        raise RuntimeError(f'Copy verification failed: {destination}')


def install(source, destination, expected):
    destination.parent.mkdir(parents=True, exist_ok=True)
    handle, filename = tempfile.mkstemp(prefix='.ei-migration-', dir=destination.parent)
    os.close(handle)
    temporary = Path(filename)
    try:
        shutil.copy2(source, temporary)
        if checksum(temporary) != expected:
            raise RuntimeError(f'Copy verification failed: {destination}')
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('plan', type=Path, help='migration-plan.json in the external backup')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--apply', action='store_true', help='verify and apply the saved plan')
    mode.add_argument('--restore', action='store_true', help='restore the unchanged installed snapshot')
    arguments = parser.parse_args()

    plan_path = arguments.plan.resolve(strict=True)
    backup = plan_path.parent
    plan = json.loads(plan_path.read_text(encoding='utf-8'))
    project = Path(plan['project']).resolve(strict=True)
    if backup.is_relative_to(project) or project.is_relative_to(backup):
        raise ValueError('The backup and the project must be separate directories')
    if not (project / 'MyGame0.lsproject').is_file():
        raise ValueError('The target directory does not contain MyGame0.lsproject')

    before = plan['before']
    writes = plan['writes']
    removed = set(plan['moves']) | set(plan['archives'])
    targets = set(writes) | removed
    if len({item.casefold() for item in targets}) != len(targets):
        raise ValueError('Case-insensitive project path collision')
    if set(writes) & removed:
        raise ValueError('A path cannot be written and removed')
    project_files = {item: safe_path(project, item) for item in targets}
    payload = {item: safe_path(backup, 'payload/' + entry['payload']) for item, entry in writes.items()}
    originals = {item: safe_path(backup, 'originals/' + item) for item in before}
    archive = {item: safe_path(backup, 'removed/' + item) for item in plan['archives']}

    actual = {item: checksum(path) for item, path in project_files.items()}
    expected_before = {item: before.get(item) for item in targets}
    expected_after = {item: writes[item]['sha256'] if item in writes else None for item in targets}
    if actual == expected_after:
        if not arguments.restore:
            print('Already applied. No files to write or move.')
            return
        for item, expected in before.items():
            if checksum(originals[item]) != expected:
                raise RuntimeError(f'Original is unavailable: {item}')
        for item, expected in before.items():
            install(originals[item], project_files[item], expected)
        for item in writes.keys() - before.keys():
            project_files[item].unlink()
        print(f'Restored {len(before)} original project files.')
        return
    if arguments.restore:
        raise RuntimeError('Restore requires the project to match the applied snapshot.')
    if actual != expected_before:
        mismatched = [item for item in sorted(targets) if actual[item] != expected_before[item]]
        raise RuntimeError(f'Project differs from the plan: {mismatched[:10]}')
    for item, entry in writes.items():
        if checksum(payload[item]) != entry['sha256']:
            raise RuntimeError(f'Payload differs from plan: {item}')

    print(f'{len(plan["moves"])} renamed files, {len(plan["archives"])} archived files, {len(writes)} outputs.')
    if not arguments.apply:
        return
    for item, expected in before.items():
        original = originals[item]
        if not original.exists():
            copy_verified(project_files[item], original, expected)
        elif checksum(original) != expected:
            raise RuntimeError(f'Backup does not match source: {item}')
    for item, destination in archive.items():
        if not destination.exists():
            copy_verified(originals[item], destination, before[item])
        elif checksum(destination) != before[item]:
            raise RuntimeError(f'Archived file does not match source: {item}')

    print('External backup verified. Installing the prepared files.')
    installed = []
    detached = []
    try:
        for item, entry in writes.items():
            install(payload[item], project_files[item], entry['sha256'])
            installed.append(item)
        for item in sorted(removed):
            if checksum(project_files[item]) != before[item]:
                raise RuntimeError(f'Project file changed during migration: {item}')
            project_files[item].unlink()
            detached.append(item)
        verified = {item: checksum(path) for item, path in project_files.items()}
        if verified != expected_after:
            raise RuntimeError('Applied project does not match the plan')
    except BaseException:
        for item in detached:
            install(originals[item], project_files[item], before[item])
        for item in reversed(installed):
            if item in originals:
                install(originals[item], project_files[item], before[item])
            else:
                project_files[item].unlink()
        raise

    emptied = {str(parent) for item in removed for parent in PurePosixPath(item).parents
               if len(parent.parts) > 1}
    for relative in sorted(emptied, key=lambda item: (-item.count('/'), item)):
        directory = safe_path(project, relative)
        if directory.is_dir():
            try:
                directory.rmdir()
            except OSError:
                continue
    print(f'Applied and verified. External backup: {backup}')


if __name__ == '__main__':
    main()

