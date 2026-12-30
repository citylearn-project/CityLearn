# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

import ast
import hashlib
import logging
import os
import posixpath
from pathlib import Path
from filelock import FileLock
from platformdirs import user_cache_dir
import shutil
import tempfile
import time
from urllib.parse import quote
from typing import Any, Dict, Iterable, Mapping, List, NamedTuple, Optional, Union
import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from citylearn.__init__ import __version__
from citylearn.utilities import FileHandler, NoiseUtils, parse_bool

LOGGER = logging.getLogger(__name__)

TOLERANCE = 0.0001
ZERO_DIVISION_PLACEHOLDER = 0.000001
MISC_DIRECTORY = os.path.join(os.path.dirname(__file__), 'misc')
QUERIES_DIRECTORY = os.path.join(MISC_DIRECTORY, 'queries')
SETTINGS_FILEPATH = os.path.join(MISC_DIRECTORY, 'settings.yaml')
LOCAL_DATA_DIRECTORY = os.path.normpath(
    os.path.join(os.path.dirname(__file__), '..', 'data')
)
LOCAL_DATA_DATASETS_DIRECTORY = os.path.join(LOCAL_DATA_DIRECTORY, 'datasets')
LOCAL_DATA_MISC_DIRECTORY = os.path.normpath(
    os.path.join(LOCAL_DATA_DIRECTORY, 'misc')
)
# Content keys of local dataset folders computed in this process: real path -> (file signature, key).
_LOCAL_DATASET_CONTENT_KEYS: Dict[str, tuple] = {}


class OfflineDataError(RuntimeError):
    """Raised when offline mode blocks network fallback or required local data is unavailable."""


def _parse_env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)

    if value is None:
        return default

    return bool(parse_bool(value, default=default, path=name))


def get_settings():
    directory = os.path.join(os.path.join(os.path.dirname(__file__), 'misc'))
    filepath = os.path.join(directory, 'settings.yaml')
    settings = FileHandler.read_yaml(filepath)

    return settings

class DataSet:
    """CityLearn input data set and schema class."""

    # Defaults for arguments left as None. The environment variables CITYLEARN_DATASET_GITHUB_ACCOUNT,
    # CITYLEARN_DATASET_REPOSITORY, CITYLEARN_DATASET_TAG and CITYLEARN_OFFLINE override them, read when
    # a DataSet is created.
    GITHUB_ACCOUNT = 'citylearn-project'
    REPOSITORY_NAME = 'CityLearn'
    REPOSITORY_TAG = f'v{__version__}'
    OFFLINE = False
    REPOSITORY_DATA_PATH = FileHandler.join_url('data')
    REPOSITORY_DATA_DATASETS_PATH = FileHandler.join_url(REPOSITORY_DATA_PATH, 'datasets')
    REPOSITORY_DATA_MISC_PATH = FileHandler.join_url(REPOSITORY_DATA_PATH, 'misc')
    # Folder of `cache_directory` that holds copies of local dataset folders, one subfolder per content key.
    CONTENT_CACHE_DIRECTORY = 'datasets_by_content'
    BATTERY_CHOICES_FILENAME = 'battery_choices.yaml'
    PV_CHOICES_FILENAME = 'lbl-tracking_the_sun-res-pv.csv'

    def __init__(
        self, github_account: str = None, repository: str = None, tag: str = None, datasets_path: str = None,
        misc_path: str = None, logging_level: int = None, offline: bool = None
    ):
        self.github_account = github_account
        self.repository = repository
        self.tag = tag
        self.datasets_path = datasets_path
        self.misc_path = misc_path
        self.logging_level = logging_level
        self.offline = offline

    @property
    def github_account(self) -> str:
        return  self.__github_account
    
    @property
    def repository(self) -> str:
        return self.__repository
    
    @property
    def tag(self) -> str:
        return self.__tag
    
    @property
    def datasets_path(self) -> str:
        return self.__datasets_path
    
    @property
    def misc_path(self) -> str:
        return self.__misc_path
    
    @property
    def cache_directory(self) -> Union[Path, str]:
        directory = user_cache_dir(
            appname=self.repository.lower(),
            appauthor=self.github_account,
            version=self.tag,
        )
        os.makedirs(directory, exist_ok=True)
        
        return directory
    
    @property
    def logging_level(self) -> int:
        return self.__logging_level

    @property
    def offline(self) -> bool:
        return self.__offline

    @property
    def local_datasets_directories(self) -> List[str]:
        env_value = os.getenv('CITYLEARN_LOCAL_DATASETS_PATH')
        env_paths = [] if env_value is None else [p for p in env_value.split(os.pathsep) if p.strip() != '']
        default_paths = [
            LOCAL_DATA_DATASETS_DIRECTORY,
            os.path.join(os.getcwd(), 'data', 'datasets'),
        ]

        return self._existing_directories([*env_paths, *default_paths])

    @property
    def local_misc_directories(self) -> List[str]:
        env_value = os.getenv('CITYLEARN_LOCAL_MISC_PATH')
        env_paths = [] if env_value is None else [p for p in env_value.split(os.pathsep) if p.strip() != '']
        default_paths = [
            LOCAL_DATA_MISC_DIRECTORY,
            os.path.join(os.getcwd(), 'data', 'misc'),
        ]

        return self._existing_directories([*env_paths, *default_paths])
    
    @github_account.setter
    def github_account(self, value: str):
        self.__github_account = os.getenv('CITYLEARN_DATASET_GITHUB_ACCOUNT', self.GITHUB_ACCOUNT) if value is None else value

    @repository.setter
    def repository(self, value: str):
        self.__repository = os.getenv('CITYLEARN_DATASET_REPOSITORY', self.REPOSITORY_NAME) if value is None else value

    @tag.setter
    def tag(self, value: str):
        self.__tag = os.getenv('CITYLEARN_DATASET_TAG', self.REPOSITORY_TAG) if value is None else value

    @datasets_path.setter
    def datasets_path(self, value: str):
        self.__datasets_path = self.REPOSITORY_DATA_DATASETS_PATH if value is None else value

    @misc_path.setter
    def misc_path(self, value: str):
        self.__misc_path = self.REPOSITORY_DATA_MISC_PATH if value is None else value

    @logging_level.setter
    def logging_level(self, value: int):
        self.__logging_level = 20 if value is None else value
        # Only an explicit level changes the package logger; the application owns the default.
        if value is not None:
            logging.getLogger('citylearn').setLevel(value)

    @offline.setter
    def offline(self, value: bool):
        self.__offline = _parse_env_bool('CITYLEARN_OFFLINE', self.OFFLINE) if value is None else bool(parse_bool(value, default=False, path='offline'))

    @staticmethod
    def _existing_directories(directories: Iterable[str]) -> List[str]:
        existing_directories: List[str] = []
        seen_directories = set()

        for directory in directories:
            if directory is None:
                continue

            normalized_directory = os.path.abspath(os.path.expanduser(str(directory)))

            if normalized_directory in seen_directories:
                continue

            if os.path.isdir(normalized_directory):
                seen_directories.add(normalized_directory)
                existing_directories.append(normalized_directory)

        return existing_directories

    @staticmethod
    def _dataset_input_files(schema: Mapping[str, Any], root_directory: str) -> List[str]:
        """Return the input files that constructing `CityLearnEnv` from `schema` reads, as the schema names them.

        This is the single list of the schema keys that name input files. It follows the loader
        (`citylearn.internal.loading`, `loading_inputs` and `loading_components`, which also open the
        dynamics and occupant models), the demand-response and robustness services, the community tariffs
        and the time axis. Only buildings the loader loads count: every building of a dynamic topology,
        otherwise those not set to `include: false`. Each value is resolved like the loader does, with
        `os.path.join(root_directory, value)`. Constructor arguments that load more than the schema includes
        (`buildings`, `deferrable_appliances`, `topology_mode`) can read files beyond this list.
        `tests/test_dataset_cache_recovery.py` records the files a construction opens so the list stays complete.
        """

        files = []

        def add(*values):
            files.extend(v for v in values if v)

        # CityLearnEnv requires topology_mode='dynamic' for such a schema, and the loader then loads every building.
        events = schema.get('topology_events', [])
        dynamic = str(schema.get('topology_mode', '')).strip().lower() == 'dynamic' or (
            isinstance(events, list) and any(isinstance(e, Mapping) for e in events)
        )

        for name, building in (schema.get('buildings') or {}).items():
            if not dynamic and not parse_bool(building.get('include', True), default=True, path=f'buildings.{name}.include'):
                continue

            add(building.get('energy_simulation'), building.get('weather'), building.get('carbon_intensity'), building.get('pricing'))

            if building.get('dynamics') is not None:
                add(building['dynamics'].get('attributes', {}).get('filename'))

            if building.get('occupant') is not None:
                attributes = building['occupant'].get('attributes', {})
                add(
                    building['occupant'].get('parameters_filename'),
                    attributes.get('setpoint_increase_model_filename'),
                    attributes.get('setpoint_decrease_model_filename'),
                )

            for charger in (building.get('chargers') or {}).values():
                schedule = charger.get('charger_simulation')
                if not isinstance(schedule, Mapping):
                    add(schedule)

            for appliance in (building.get('deferrable_appliances') or {}).values():
                add(appliance.get('cycle_profiles_file'), appliance.get('flexibility_schedule_file'))

            for escalator in (building.get('escalators') or {}).values():
                add(escalator.get('simulation') or escalator.get('simulation_file'))

            pv = building.get('pv')

            if pv is not None and parse_bool(pv.get('autosize', False), default=False, path=f'buildings.{name}.pv.autosize'):
                add((pv.get('autosize_attributes') or {}).get('epw_filepath'))

        for service, key in (('demand_response', 'requests_file'), ('robustness', 'events_file')):
            config = schema.get(service) or {}

            if parse_bool(config.get('enabled', False), default=False, path=f'{service}.enabled'):
                add(config.get(key))

        market_block = schema.get('community_market') or {}
        market_attrs = market_block.get('attributes') if isinstance(market_block.get('attributes'), Mapping) else {}
        add(*((market_attrs.get('tariff_files') if market_attrs else None) or {}).values())
        calendar = (schema.get('time_axis') or {}).get('calendar_file')

        # The time axis reads the implicit Portugal calendar only when it exists, so it is never missing.
        if (
            calendar is None and str(schema.get('dataset_contract_version', '')).startswith('portugal-native')
            and os.path.isfile(os.path.join(root_directory, 'shared', 'calendar.parquet'))
        ):
            calendar = 'shared/calendar.parquet'

        add(calendar)

        return list(dict.fromkeys(files))

    @classmethod
    def _missing_dataset_files(cls, directory: Union[Path, str]) -> List[str]:
        """Return the files of the dataset in `directory` that its loading needs but that do not exist."""

        directory = str(directory)
        schema_filepath = os.path.join(directory, 'schema.json')

        if not os.path.isfile(schema_filepath):
            return ['schema.json']

        schema = FileHandler.read_json(schema_filepath)

        return [
            f for f in cls._dataset_input_files(schema, directory)
            if not os.path.isfile(os.path.join(directory, f))
        ]

    def _local_dataset_roots(self, name: str) -> List[str]:
        """Folders with a schema.json that hold dataset `name`, other than its cache folder.

        They are `name` itself when it is such a folder, then `name` under each local datasets root.
        """

        normalized_name = str(name).strip()
        cache_root = os.path.join(self.cache_directory, 'datasets', Path(normalized_name.rstrip('/')).name)
        cache_root = os.path.normcase(os.path.realpath(cache_root))
        candidates = [Path(normalized_name).expanduser()]
        candidates += [Path(root) / normalized_name for root in self.local_datasets_directories]
        roots = []

        for candidate in candidates:
            if candidate.is_dir() and (candidate / 'schema.json').is_file():
                root = str(candidate.resolve())

                if os.path.normcase(root) != cache_root and root not in roots:
                    roots.append(root)

        return roots

    def _find_local_dataset_root(self, name: str) -> Optional[str]:
        """Return the first complete local copy of dataset `name`, or None."""

        return next((r for r in self._local_dataset_roots(name) if len(self._missing_dataset_files(r)) == 0), None)

    def _find_local_misc_filepath(self, filename: str) -> Optional[str]:
        for root in self.local_misc_directories:
            filepath = Path(root) / filename

            if filepath.is_file():
                return str(filepath.resolve())

        return None

    def _get_local_dataset_names(self) -> List[str]:
        dataset_names = set()

        for root in self.local_datasets_directories:
            for dataset_path in Path(root).iterdir():
                if dataset_path.is_dir() and (dataset_path / 'schema.json').is_file():
                    dataset_names.add(dataset_path.name)

        return sorted(dataset_names)

    def get_schema(self, name: str) -> dict:
        schema_filepath = self.get_dataset(name)
        schema = FileHandler.read_json(schema_filepath)
        schema['root_directory'] = os.path.split(Path(schema_filepath).absolute())[0]

        return schema

    @staticmethod
    def _directory_signature(directory: Union[Path, str]) -> tuple:
        """Return `(relative path, size, mtime in ns)` of every file under `directory`, sorted by path."""

        directory = str(directory)
        entries = []

        for root, _, filenames in os.walk(directory, followlinks=True):
            for filename in filenames:
                filepath = os.path.join(root, filename)
                stat = os.stat(filepath)
                relative_path = os.path.relpath(filepath, directory).replace(os.sep, '/')
                entries.append((relative_path, stat.st_size, stat.st_mtime_ns))

        return tuple(sorted(entries))

    @staticmethod
    def _hash_directory(directory: Union[Path, str], signature: tuple) -> str:
        """Return the content key of the files in `signature`: a digest of their relative paths and bytes."""

        digest = hashlib.sha256()

        for relative_path, _, _ in signature:
            file_digest = hashlib.sha256()

            with open(os.path.join(str(directory), *relative_path.split('/')), 'rb') as f:
                for chunk in iter(lambda: f.read(1 << 20), b''):
                    file_digest.update(chunk)

            digest.update(relative_path.encode('utf-8') + b'\0' + file_digest.digest())

        return digest.hexdigest()[:16]

    @classmethod
    def _content_key(cls, directory: Union[Path, str]) -> str:
        """Return the content key of the local dataset folder `directory`.

        The key is a digest of the relative path and bytes of every file in the folder, so two folders get
        the same key exactly when they hold the same files. Hashing a large dataset takes a moment, so the
        key is kept for the rest of the process and computed again only when the size or modification
        time of a file changes, or a file is added or removed; a cache hit then costs one `stat` per file.
        """

        directory = os.path.realpath(str(directory))
        signature = cls._directory_signature(directory)
        known = _LOCAL_DATASET_CONTENT_KEYS.get(directory)

        if known is not None and known[0] == signature:
            return known[1]

        key = cls._hash_directory(directory, signature)
        _LOCAL_DATASET_CONTENT_KEYS[directory] = (signature, key)

        return key

    def get_dataset(self, name: str, directory: Union[Path, str] = None) -> str:
        dataset_name = Path(str(name).rstrip('/')).name
        datasets_directory = os.path.join(self.cache_directory, 'datasets')
        path = FileHandler.join_url(self.datasets_path, dataset_name)
        local_root_directory = self._find_local_dataset_root(str(name))

        if local_root_directory is not None:
            # A complete local copy, such as `data/datasets` of a checkout, is cached under the key of its
            # content, not only under the release tag. Checkouts or versions with different files then never
            # read each other's copy, even when they share the tag, and a published copy is never replaced:
            # different content goes to a new folder, so environments that read the old one are not disturbed.
            key = self._content_key(local_root_directory)
            root_directory = os.path.join(self.cache_directory, self.CONTENT_CACHE_DIRECTORY, key, dataset_name)

            if len(self._missing_dataset_files(root_directory)) > 0:
                def copy(staging: str):
                    shutil.copytree(local_root_directory, staging, dirs_exist_ok=True)
                    copied_key = self._hash_directory(staging, self._directory_signature(staging))

                    if copied_key != key:
                        raise RuntimeError(
                            f"The local dataset '{local_root_directory}' changed while it was being cached. Try again."
                        )

                self._publish_directory(root_directory, copy)

            schema_filepath = os.path.join(root_directory, 'schema.json')

        else:
            # Downloads are cached under the release tag that `cache_directory` is named after.
            root_directory = os.path.join(datasets_directory, dataset_name)
            schema_filepath = os.path.join(root_directory, 'schema.json')
            # The cached dataset is complete when its schema and every input file the schema loads exist. An
            # interrupted download by an earlier version can leave schema.json without the files it names.
            missing_files = self._missing_dataset_files(root_directory)

            if len(missing_files) > 0:
                if self.offline:
                    local_directories = self.local_datasets_directories
                    local_directories_message = ', '.join(local_directories) if len(local_directories) > 0 else '(none)'
                    cached_message = (
                        f"The cached copy at '{root_directory}' lacks {', '.join(missing_files)}."
                        if os.path.isfile(schema_filepath) else f"There is no cached schema '{schema_filepath}'."
                    )
                    incomplete_message = ''.join(
                        f" The local copy at '{r}' lacks {', '.join(self._missing_dataset_files(r))}."
                        for r in self._local_dataset_roots(str(name))
                    )
                    raise OfflineDataError(
                        f"Offline mode is enabled and no complete copy of dataset '{dataset_name}' was found locally. "
                        f"{cached_message}{incomplete_message} Checked local dataset roots: {local_directories_message}. "
                        "Pass a local schema.json file path, place the complete dataset under one of the local roots "
                        "(CITYLEARN_LOCAL_DATASETS_PATH adds one) or disable offline mode (CITYLEARN_OFFLINE=0 or "
                        "offline=False) to download it."
                    )

                LOGGER.info(
                    f'The {dataset_name} dataset does not exist or is incomplete in the cache and local roots. Will download from '
                    f'{self.github_account}/{self.repository}/tree/{self.tag} GitHub repository and write to {datasets_directory}. '
                    f'Next time DataSet.get_dataset(\'{dataset_name}\') is called, it will read '
                    'from cache unless DataSet.clear_cache is run first.'
                )
                files = self._get_github_dataset_files(path)
                self._require_parquet_engine(dataset_name, [relative_path for relative_path, _ in files])
                session = self.get_requests_session()

                def download(staging: str):
                    for relative_path, url in files:
                        self._download_file(url, os.path.join(staging, *relative_path.split('/')), session=session)

                self._publish_directory(root_directory, download)

        if directory is not None:
            # Copy into `directory/<dataset name>`, the location of the returned schema.
            target_directory = os.path.join(directory, dataset_name)
            os.makedirs(target_directory, exist_ok=True)
            shutil.copytree(root_directory, target_directory, dirs_exist_ok=True)
            schema_filepath = os.path.join(target_directory, 'schema.json')

        return schema_filepath

    @staticmethod
    def _relative_dataset_path(relative_path: str, source: str) -> str:
        parts = relative_path.split('/')

        if relative_path.startswith('/') or any(p in ('', '.', '..') or '\\' in p for p in parts):
            raise ValueError(f'Invalid dataset path: {source}')

        return relative_path

    def _get_github_dataset_files(self, path: str) -> List[tuple]:
        """Return `(relative path, download URL)` for every file of the dataset at `path`, subfolders included.

        The parent folder listing gives the dataset's Git tree, which one recursive Git trees request lists
        in full, so a download costs two GitHub API requests however deeply the dataset is nested. Files
        are then fetched from raw.githubusercontent.com, which does not count towards the API rate limit.
        """

        parent, _, name = path.rstrip('/').rpartition('/')
        entry = None

        if parent:
            entry = next((
                c for c in self.get_github_contents(parent)
                if c.get('type') == 'dir' and c.get('name') == name and c.get('sha')
            ), None)

        if entry is not None:
            return self._get_github_tree_files(path, entry['sha'], entry.get('path', path))

        files = []

        for c in self.get_github_contents(path):
            name = self._relative_dataset_path(c['name'], c.get('path', c['name']))

            if c['type'] == 'file':
                files.append((name, c['download_url']))

            elif c['type'] == 'dir':
                files += [
                    (f'{name}/{relative_path}', url) for relative_path, url
                    in self._get_github_tree_files(FileHandler.join_url(path, name), c['sha'], c['path'])
                ]

            else:
                raise ValueError(f"Unsupported dataset entry: {c.get('path', name)} ({c['type']})")

        return files

    def _get_github_tree_files(self, path: str, sha: str, source: str) -> List[tuple]:
        files = []

        for t in self.get_github_tree(sha):
            if t['type'] == 'blob':
                relative_path = self._relative_dataset_path(t['path'], f"{source}/{t['path']}")
                files.append((relative_path, self.get_github_raw_url(FileHandler.join_url(path, relative_path))))

            elif t['type'] != 'tree':
                raise ValueError(f"Unsupported dataset entry: {source}/{t['path']} ({t['type']})")

        return files

    def get_github_tree(self, sha: str) -> List[Mapping[str, Any]]:
        """Return every entry below the Git tree `sha`, recursively."""

        if self.offline:
            raise OfflineDataError(
                'Offline mode is enabled and GitHub access is disabled. '
                'Provide local data files or disable offline mode.'
            )

        url = FileHandler.join_url('https://api.github.com/repos/', self.github_account, self.repository, 'git', 'trees', sha)
        response = self.get_requests_session().get(url, params=dict(recursive=1), **self._github_api_kwargs())

        if response.status_code != 200:
            raise Exception(f'Unable to get response from GitHub API for endpoint: {url}.'\
                f'\rReturned status code: {response.status_code};\rContent: {response.content}')

        tree = response.json()

        if tree.get('truncated'):
            raise Exception(f'GitHub API returned a truncated tree for endpoint: {url}.')

        return tree['tree']

    @staticmethod
    def _github_api_kwargs() -> Mapping[str, Any]:
        """Authenticate GitHub API requests with `CITYLEARN_GITHUB_TOKEN` or `GITHUB_TOKEN` when set.

        Anonymous requests are limited to 60 per hour; authenticated ones to 5,000.
        """

        token = os.getenv('CITYLEARN_GITHUB_TOKEN') or os.getenv('GITHUB_TOKEN')

        return dict(headers={'Authorization': f'Bearer {token}'}) if token else {}

    def get_github_raw_url(self, path: str) -> str:
        return FileHandler.join_url(
            'https://raw.githubusercontent.com', self.github_account, self.repository, self.tag, quote(path)
        )

    @staticmethod
    def _move_directory(source: str, target: str) -> None:
        """Rename a folder, and try again for up to 3 s when the system refuses it.

        Windows refuses to rename a folder while a program has one of its files open. A virus scanner can do this
        for a moment with files that were just written.
        """

        for delay_s in (0.1, 0.2, 0.4, 0.8, 1.5):
            try:
                os.rename(source, target)
                return

            except PermissionError:
                time.sleep(delay_s)

        os.rename(source, target)

    @classmethod
    def _publish_directory(cls, target_directory: str, populate) -> None:
        """Fill a dataset folder in a private staging folder, then move it into place.

        Concurrent first downloads used to write into, and delete, the same cache folder. A dataset
        now appears under `target_directory` only when complete, that is when its schema and every
        input file the schema loads exist; a process that loses the race to publish keeps the complete
        copy that won. Publishing, including the replacement of an incomplete folder left by an earlier
        version, holds a lock and checks again for a complete copy first, so a complete published
        dataset is never removed. Copies of local datasets are published under their content key, so a
        complete copy is never replaced by different files either; only a damaged one, with input files
        missing, is moved aside.
        """

        parent = os.path.dirname(target_directory)
        name = os.path.basename(target_directory)
        os.makedirs(parent, exist_ok=True)
        staging = tempfile.mkdtemp(prefix=f'.{name}-', dir=parent)
        stale = None

        try:
            populate(staging)
            missing_files = cls._missing_dataset_files(staging)

            if len(missing_files) > 0:
                raise FileNotFoundError(f"Dataset {name} lacks {', '.join(missing_files)} and was not cached.")

            # One lock per dataset, held by threads and processes alike and released by the operating
            # system if its holder dies. Downloads still run in parallel; only publishing is serialised.
            with FileLock(os.path.join(parent, f'.{name}.lock')):
                if len(cls._missing_dataset_files(target_directory)) > 0:
                    if os.path.isdir(target_directory):
                        # Incomplete folder, e.g. left by an interrupted download of an earlier version. Move it
                        # aside in one step (it is either gone or untouched), delete it after the lock.
                        stale = tempfile.mkdtemp(prefix=f'.{name}-stale-', dir=parent)
                        cls._move_directory(target_directory, os.path.join(stale, name))

                    cls._move_directory(staging, target_directory)
                    staging = None

        finally:
            for directory in (staging, stale):
                if directory is not None:
                    shutil.rmtree(directory, ignore_errors=True)

    @staticmethod
    def _write_file(filepath: str, write) -> None:
        """Call `write` with a temporary path, then move it to `filepath`, so readers never see a partial file."""

        directory = os.path.dirname(filepath)
        os.makedirs(directory, exist_ok=True)
        descriptor, temporary = tempfile.mkstemp(prefix='.write-', dir=directory)
        os.close(descriptor)

        try:
            write(temporary)
            os.replace(temporary, filepath)

        except BaseException:
            if os.path.exists(temporary):
                os.remove(temporary)

            raise

    @classmethod
    def _copy_file(cls, source: str, filepath: str) -> None:
        """Copy under a temporary name, then move into place, so readers never see a partial file."""

        cls._write_file(filepath, lambda temporary: shutil.copyfile(source, temporary))

    def _download_file(self, url: str, filepath: str, session: requests.Session = None) -> None:
        """Download `url` to `filepath`, raising on an error response instead of caching it as data.

        The content is written under a temporary name and then moved into place, so an interrupted
        download never leaves a partial file under the cached name.
        """

        session = self.get_requests_session() if session is None else session
        response = session.get(url)
        response.raise_for_status()
        directory = os.path.dirname(filepath)
        os.makedirs(directory, exist_ok=True)
        descriptor, temporary = tempfile.mkstemp(prefix='.download-', dir=directory)

        try:
            with os.fdopen(descriptor, 'wb') as f:
                f.write(response.content)

            os.replace(temporary, filepath)

        except BaseException:
            if os.path.exists(temporary):
                os.remove(temporary)

            raise

    @staticmethod
    def _require_parquet_engine(dataset_name: str, relative_paths: Iterable[str]):
        """Fail before a download when the dataset has Parquet files and no Parquet engine is installed."""

        if not any(str(p).lower().endswith(('.parquet', '.pq', '.parq')) for p in relative_paths):
            return

        try:
            import pyarrow  # noqa: F401
        except ImportError as error:
            raise ImportError(
                f"Dataset '{dataset_name}' stores its time series as Parquet files, which need pyarrow, an optional "
                'dependency of CityLearn. Install it with: pip install "citylearn[parquet]"'
            ) from error

    def get_dataset_names(self) -> List[str]:
        filepath = os.path.join(self.cache_directory, 'dataset_names.json')
        local_dataset_names = self._get_local_dataset_names()

        if len(local_dataset_names) > 0:
            cached_dataset_names = FileHandler.read_json(filepath) if os.path.isfile(filepath) else []
            contents = sorted(set(local_dataset_names).union(cached_dataset_names))

        elif os.path.isfile(filepath):
            contents = FileHandler.read_json(filepath)

        elif self.offline:
            local_directories = self.local_datasets_directories
            local_directories_message = ', '.join(local_directories) if len(local_directories) > 0 else '(none)'
            raise OfflineDataError(
                'Offline mode is enabled and dataset names are not cached and no local datasets were found. '
                f'Checked the cache at {self.cache_directory} and the local dataset roots: {local_directories_message}. '
                'To use offline mode, run once online to fill the cache, set CITYLEARN_LOCAL_DATASETS_PATH to a '
                'folder that holds dataset folders, or pass a local schema.json path. Set CITYLEARN_OFFLINE=0 or '
                'offline=False to download.'
            )

        else:
            # Concurrent first calls list the datasets once: the others wait, then read the cached list.
            with FileLock(os.path.join(self.cache_directory, '.dataset_names.json.lock')):
                if os.path.isfile(filepath):
                    contents = FileHandler.read_json(filepath)

                else:
                    LOGGER.info(f'The dataset names do not exist in the cache. Will download from '
                        f'{self.github_account}/{self.repository}/tree/{self.tag} GitHub repository and write to {filepath}. '
                            'Next time DataSet.get_dataset_names is called, it will read '
                                'from cache unless DataSet.clear_cache is run first.')
                    contents = [
                        r['name'] for r in self.get_github_contents(self.datasets_path)
                        if r.get('type') == 'dir' and posixpath.dirname(r['path']) == self.datasets_path.strip('/')
                    ]
                    # Readers do not take the lock, so they must never see a partly written file.
                    self._write_file(filepath, lambda f: FileHandler.write_json(f, contents))

        contents = sorted(contents)

        return contents
    
    def _ensure_misc_cached_file(self, filename: str, label: str) -> str:
        """Return the cached path of misc file `filename`, copying it from a local misc root or downloading it first.

        Concurrent first calls fetch the file once: the others wait, then use the cached copy.
        """

        misc_directory = os.path.join(self.cache_directory, 'misc')
        filepath = os.path.join(misc_directory, filename)

        if os.path.isfile(filepath):
            return filepath

        os.makedirs(misc_directory, exist_ok=True)

        with FileLock(os.path.join(misc_directory, f'.{filename}.lock')):
            if os.path.isfile(filepath):
                return filepath

            # Prefer local data to avoid unnecessary network usage.
            local_filepath = self._find_local_misc_filepath(filename)

            if local_filepath is not None:
                self._copy_file(local_filepath, filepath)

                return filepath

            if self.offline:
                local_directories = self.local_misc_directories
                local_directories_message = ', '.join(local_directories) if len(local_directories) > 0 else '(none)'
                raise OfflineDataError(
                    f"Offline mode is enabled and '{filename}' was not found locally. "
                    f"Checked cache file '{filepath}' and local misc roots: {local_directories_message}."
                )

            LOGGER.info(f'The {label} data does not exist in the cache. Will download from '
                f'{self.github_account}/{self.repository}/tree/{self.tag} GitHub repository and write to {misc_directory}. '
                    'Next time it is requested, it will read from cache unless DataSet.clear_cache is run first.')
            path = FileHandler.join_url(self.misc_path)
            urls = [f['download_url'] for f in self.get_github_contents(path) if f.get('name') == filename]

            if len(urls) == 0:
                raise FileNotFoundError(f"'{filename}' is not in {path} of {self.github_account}/{self.repository}@{self.tag}.")

            self._download_file(urls[0], filepath)

        return filepath

    def get_pv_sizing_data(self) -> pd.DataFrame:
        """Reads and returns LBNL''s Tracking The Sun dataset that has been prefilered for completeness.
        
        Returns
        -------
        data: pd.DataFrame
        """

        filepath = self._ensure_misc_cached_file(self.PV_CHOICES_FILENAME, 'PV sizing')
        data = pd.read_csv(filepath, low_memory=False)
        
        return data
    
    def get_battery_sizing_data(self) -> Mapping[str, Union[float, str]]:
        """Reads and returns internally defined real world manufacturer models.
        
        Returns
        -------
        data: Mapping[str, Union[float, str]]
        """

        filepath = self._ensure_misc_cached_file(self.BATTERY_CHOICES_FILENAME, 'battery sizing')
        data = FileHandler.read_yaml(filepath)
        data = pd.DataFrame([{'model': k, **v['attributes']} for k, v in data.items()])
        data = data.set_index('model')

        return data
    
    def clear_cache(self):
        if os.path.isdir(self.cache_directory):
            shutil.rmtree(self.cache_directory)
        
        else:
            pass

    def get_github_contents(self, path: str = None) -> List[Mapping[str, Any]]:
        if self.offline:
            raise OfflineDataError(
                'Offline mode is enabled and GitHub access is disabled. '
                'Provide local data files or disable offline mode.'
            )

        base_url = FileHandler.join_url('https://api.github.com/repos/', self.github_account, self.repository, 'contents')
        url = base_url if path is None else FileHandler.join_url(base_url, path)
        params = dict(ref=self.tag)
        contents = self.get_requests_session().get(url, params=params, **self._github_api_kwargs())

        if contents.status_code == 200:
            contents = contents.json()

        else:
            raise Exception(f'Unable to get response from GitHub API for endpoint: {url}.'\
                f'\rReturned status code: {contents.status_code};\rContent: {contents.content}')

        return contents
    
    @staticmethod
    def get_requests_session(**kwargs) -> requests.Session:
        session = requests.Session()
        kwargs = {
            'total': 5,
            'backoff_factor': 1,
            # 429: GitHub rate limiting; Retry honours its Retry-After header.
            'status_forcelist': [400, 429, 500, 502, 503, 504],
            **kwargs
        }
        retries = Retry(**kwargs)
        session.mount('http://', HTTPAdapter(max_retries=retries))
        session.mount('https://', HTTPAdapter(max_retries=retries))
        
        return session
    


def add_robustness_noise(values, noise_std: float, random_state=None, lower: float = None, upper: float = None,
                         zero_stays_zero: bool = False) -> np.ndarray:
    """Add Gaussian robustness noise to a time series without leaving its physical range.

    The noise is additive with standard deviation `noise_std` in the unit of the series; it is not scaled by the
    series. It is drawn exactly as for an unbounded series, so the noise of the other series is unchanged, and
    with `noise_std` <= 0 the series is returned unchanged. Where the noise-free value lies within
    [`lower`, `upper`], the noisy value is clipped to that range; values already outside it keep their noise.
    With `zero_stays_zero`, values that are zero without noise (solar quantities at night) get no noise.
    """

    base = np.array(values, dtype='float32')
    noisy = base + NoiseUtils.generate_gaussian_noise(base, noise_std, random_state=random_state)
    if noise_std <= 0:
        return noisy

    low = -np.inf if lower is None else float(lower)
    high = np.inf if upper is None else float(upper)
    inside = (base >= low) & (base <= high)
    noisy = np.where(inside, np.clip(noisy, low, high), noisy).astype('float32', copy=False)
    if zero_stays_zero:
        noisy = np.where(base == 0.0, base, noisy)

    return noisy


class TimeSeriesData:
    """Generic time series data class.
    
    Each variable is stored in full as ``_<name>`` and read as ``<name>``, the part of it between
    `start_time_step` and `end_time_step`. The windowed values are kept in the instance
    ``__dict__``, so reading a variable is a plain attribute lookup. They are refreshed when a
    variable is set or the window changes, and they are left out of pickles and copies, which
    rebuild them from the full variables.
    
    Parameters
    ----------
    variable: np.array, optional
        A generic time series variable.
    start_time_step: int, optional
        Time step to start reading variables.
    end_time_step: int, optional
         Time step to end reading variables.
    """

    def __init__(self, variable: Iterable = None, start_time_step: int = None, end_time_step: int = None):
        self.variable = variable if variable is None else np.array(variable)
        self.start_time_step = start_time_step
        self.end_time_step = end_time_step

    @staticmethod
    def _slice_variable(variable: Any, start_time_step: int, end_time_step: int):
        if isinstance(variable, np.ndarray):
            start_index = 0 if start_time_step is None else start_time_step
            end_index = variable.shape[0] if end_time_step is None else end_time_step + 1
            return variable[start_index:end_index]

        if isinstance(variable, (list, tuple)):
            start_index = 0 if start_time_step is None else start_time_step
            end_index = len(variable) if end_time_step is None else end_time_step + 1
            return variable[start_index:end_index]

        return variable

    def _refresh_windowed_variables(self):
        data = self.__dict__
        start_time_step = data.get('_start_time_step')
        end_time_step = data.get('_end_time_step')

        for key, variable in list(data.items()):
            # `_<name>` is a full variable. A name that starts with an underscore is stored as
            # `__<name>` and read through `__getattr__`.
            if key.startswith('_') and not key.startswith('__'):
                data[key[1:]] = self._slice_variable(variable, start_time_step, end_time_step)

    def __getattr__(self, name: str, start_time_step: int = None, end_time_step: int = None):
        """Returns values of the named variable within the specified time steps and
        is useful for selecting episode-specific observation."""
        
        # not the most elegant solution tbh
        try:
            variable = self.__dict__[f'_{name}']
        except KeyError:
            raise AttributeError(f'_{name}')
        explicit_start = start_time_step is not None
        explicit_end = end_time_step is not None
        start_time_step = self.start_time_step if start_time_step is None else start_time_step
        end_time_step = self.end_time_step if end_time_step is None else end_time_step
        offset = int(self.__dict__.get('_time_step_offset', 0) or 0)

        if offset != 0 and explicit_start:
            start_time_step -= offset

        if offset != 0 and explicit_end:
            end_time_step -= offset

        return self._slice_variable(variable, start_time_step, end_time_step)
        
    def __setattr__(self, name: str, value: Any):
        """Sets named variable.
        
        Variables are named with a single underscore prefix.
        """

        data = self.__dict__
        data[f'_{name}'] = value

        if name.startswith('_'):
            return

        if name in ('start_time_step', 'end_time_step'):
            self._refresh_windowed_variables()
        else:
            data[name] = self._slice_variable(value, data.get('_start_time_step'), data.get('_end_time_step'))

    def __getstate__(self) -> Dict[str, Any]:
        return {key: value for key, value in self.__dict__.items() if key.startswith('_')}

    def __setstate__(self, state: Mapping[str, Any]):
        self.__dict__.update(state)
        self._refresh_windowed_variables()

class EnergySimulation(TimeSeriesData):
    """`Building` `energy_simulation` data class.

    Parameters
    ----------
    month : np.array
        Month time series value ranging from 1 - 12.
    hour : np.array
        Hour time series value ranging from 1 - 24.
    minutes : np.array
        Minutes time series value ranging from 0 - 60.
    seconds : np.array
        Seconds time series value ranging from 0 - 59. Optional, but needed to
        infer dataset cadence below one minute.
    day_type : np.array
        Numeric day of week time series ranging from 1 - 8 where 1 - 7 is Monday - Sunday and 8 is reserved for special days e.g. holiday.
    indoor_dry_bulb_temperature : np.array
        Average building dry bulb temperature time series in [C].
    non_shiftable_load : np.array
        Total building non-shiftable plug and equipment loads time series in [kWh].
    dhw_demand : np.array
        Total building domestic hot water demand time series in [kWh].
    cooling_demand : np.array
        Total building space cooling demand time series in [kWh].
    heating_demand : np.array
        Total building space heating demand time series in [kWh].
    solar_generation : np.array
        Inverter output per 1 kW of PV system time series in [W/kW].
    daylight_savings_status : np.array, optional
        Daylight saving status time series signal of 0 or 1 indicating inactive  or active daylight saving respectively.
    average_unmet_cooling_setpoint_difference : np.array, optional
        Average difference between `indoor_dry_bulb_temperature` and cooling temperature setpoints time series in [C].
    indoor_relative_humidity : np.array, optional
        Average building relative humidity time series in [%].
    occupant_count: np.array, optional
        Building occupant count time series in [people].
    indoor_dry_bulb_temperature_cooling_set_point: np.array
        Average building dry bulb temperature cooling set point time series in [C].
    indoor_dry_bulb_temperature_heating_set_point: np.array
        Average building dry bulb temperature heating set point time series in [C].
    hvac_mode: np.array, default: 1
        Cooling and heating device availability. If 0, both HVAC devices are unavailable (off), if 1,
        the cooling device is available for space cooling and if 2, the heating device is available
        for space heating only. Automatic (auto) mode is 3 and allows for either cooling or heating 
        depending on the control action. The default is to set the mode to cooling at all times. 
        The HVAC devices are always available for cooling and heating storage charging irrespective 
        of the hvac mode.
    power_outage np.array, default: 0
        Signal for power outage. If 0, there is no outage and building can draw energy from grid. 
        If 1, there is a power outage and building can only use its energy resources to meet loads.
    comfort_band np.array, default: 2
        Occupant comfort band above the `indoor_dry_bulb_temperature_cooling_set_point` and below the `indoor_dry_bulb_temperature_heating_set_point` [C]. The value is added
        to and subtracted from the set point to set the upper and lower bounds of comfort bound.
    start_time_step: int, optional
        Time step to start reading variables.
    end_time_step: int, optional
        Time step to end reading variables.
    """

    DEFUALT_COMFORT_BAND = 2.0

    #: Share of row intervals that must agree with the inferred dataset step.
    TIME_STEP_INFERENCE_MIN_AGREEMENT = 0.9

    @classmethod
    def infer_time_step_seconds(
        cls, hour: np.ndarray, minutes: np.ndarray = None, seconds: np.ndarray = None, *, seconds_per_time_step: float = None,
    ) -> Union[float, None]:
        """Infer the dataset step, in seconds, from the calendar columns of every row.

        The step is the median interval between consecutive rows, wrapped at midnight, so that an isolated
        irregular row (a typo, or a daylight-saving jump in local-time data) does not change it. Repeated
        stamps (zero intervals) are left out: they are the padding of a member that is active for part of
        a dynamic-topology window. When fewer than `TIME_STEP_INFERENCE_MIN_AGREEMENT` of the other intervals
        equal that step the rows mix cadences, and a `ValueError` is raised. Rows finer than the resolution
        of their calendar columns (e.g. 15-second rows without a `seconds` column) repeat their stamps and
        cannot be timed from them, so the step is then `seconds_per_time_step`. Returns `None` for fewer
        than two rows.
        """

        hour = np.asarray(hour)

        if len(hour) < 2:
            return None

        if seconds is not None and minutes is not None and len(seconds) > 1 and len(minutes) > 1:
            clock = hour.astype('int64')*3600 + np.asarray(minutes, dtype='int64')*60 + np.asarray(seconds, dtype='int64')
            resolution = 1

        elif minutes is not None and len(minutes) > 1:
            clock = hour.astype('int64')*3600 + np.asarray(minutes, dtype='int64')*60
            resolution = 60

        else:
            clock = hour.astype('int64')*3600
            resolution = 3600

        intervals = np.mod(np.diff(clock), 24*3600)
        changed = intervals[intervals != 0]
        fallback = None if seconds_per_time_step is None else float(seconds_per_time_step)

        if len(changed) == 0 or (len(changed) < len(intervals) and fallback is not None and fallback < resolution):
            return fallback

        step = float(np.median(changed))
        agreement = float(np.mean(changed == step))

        if agreement < cls.TIME_STEP_INFERENCE_MIN_AGREEMENT:
            irregular = np.flatnonzero((intervals != step) & (intervals != 0))[:5]
            raise ValueError(
                f'Cannot infer the dataset time step: only {agreement:.1%} of the row intervals equal the median '
                f'interval of {step:g} s. The rows mix cadences or have irregular timestamps; the first irregular '
                f'intervals end at rows {(irregular + 1).tolist()}. Fix the calendar columns, or declare the step '
                'with the schema key dataset_seconds_per_time_step.'
            )

        return step

    def __init__(
        self, month: Iterable[int], hour: Iterable[int], day_type: Iterable[int],
         indoor_dry_bulb_temperature: Iterable[float], 
        non_shiftable_load: Iterable[float], dhw_demand: Iterable[float], cooling_demand: Iterable[float], heating_demand: Iterable[float], solar_generation: Iterable[float], 
        daylight_savings_status: Iterable[int] = None, average_unmet_cooling_setpoint_difference: Iterable[float] = None, indoor_relative_humidity: Iterable[float] = None, occupant_count: Iterable[int] = None, indoor_dry_bulb_temperature_cooling_set_point: Iterable[int] = None, indoor_dry_bulb_temperature_heating_set_point: Iterable[int] = None, hvac_mode: Iterable[int] = None, power_outage: Iterable[int] = None, comfort_band: Iterable[float] = None, start_time_step: int = None, end_time_step: int = None,  seconds_per_time_step: int = None, minutes: Iterable[int] = None, seconds: Iterable[int] = None, time_step_ratios: List[float] = None, noise_std = 0.0,
        noise_seed=None,
        noise_start_index=0,
        dataset_seconds_per_time_step=None,
    ):
        super().__init__(start_time_step=start_time_step, end_time_step=end_time_step)
        self.noise_std = noise_std
        from citylearn.utilities import IndexedNoise
        noise_random_state = None if noise_seed is None else IndexedNoise(noise_seed, noise_start_index)
        self.month = np.array(month, dtype='int32')
        self.hour = np.array(hour, dtype='int32')
        self.day_type = np.array(day_type, dtype='int32')
        self.indoor_dry_bulb_temperature = np.clip(
            np.array(indoor_dry_bulb_temperature, dtype='float32') + 
            NoiseUtils.generate_gaussian_noise(indoor_dry_bulb_temperature, self.noise_std, random_state=noise_random_state),
            -90, 57
        )
        self.non_shiftable_load = np.array(non_shiftable_load, dtype = 'float32')
        self.dhw_demand = np.array(dhw_demand, dtype = 'float32')
        
        # set space demands and check there is not cooling and heating demand at same time step
        self.cooling_demand = np.array(cooling_demand, dtype = 'float32')
        self.heating_demand = np.array(heating_demand, dtype = 'float32')
        assert (self.cooling_demand*self.heating_demand).sum() == 0, 'Cooling and heating in the same time step is not allowed.'

        # Generation cannot be negative, and there is none to perturb at night.
        self.solar_generation = add_robustness_noise(
            solar_generation, self.noise_std, noise_random_state, lower=0.0, zero_stays_zero=True,
        )

        # optional
        self.minutes = np.array(minutes, dtype='int32') if minutes is not None else None
        self.seconds = np.array(seconds, dtype='int32') if seconds is not None else None
        # A declared dataset step (schema key or canonical calendar) replaces the inference below.
        time_delta_seconds = None if dataset_seconds_per_time_step is not None else self.infer_time_step_seconds(
            self.hour, self.minutes, self.seconds, seconds_per_time_step=seconds_per_time_step,
        )

        base_step_seconds = None

        if time_delta_seconds is not None:
            # Convert dataset spacing to seconds (guard against zero/negative values)
            candidate = max(1, time_delta_seconds)
            base_step_seconds = candidate

        if dataset_seconds_per_time_step is not None:
            if not np.isfinite(dataset_seconds_per_time_step) or dataset_seconds_per_time_step <= 0:
                raise ValueError("Invalid declared dataset interval")
            base_step_seconds = float(dataset_seconds_per_time_step)

        time_step_ratio = (
            seconds_per_time_step / base_step_seconds
            if seconds_per_time_step and base_step_seconds
            else None
        )
        self.dataset_seconds_per_time_step = base_step_seconds
        ratios = [] if time_step_ratios is None else list(time_step_ratios)
        ratios.append(time_step_ratio)
        self.time_step_ratios = ratios

        self.noise_std = noise_std

        self.daylight_savings_status = np.zeros(len(solar_generation), dtype='int32') if daylight_savings_status is None else np.array(daylight_savings_status, dtype='int32')
        self.average_unmet_cooling_setpoint_difference = np.zeros(len(solar_generation), dtype='float32') if average_unmet_cooling_setpoint_difference is None else np.array(average_unmet_cooling_setpoint_difference, dtype='float32')
        self.indoor_relative_humidity = np.zeros(len(solar_generation), dtype='float32') if indoor_relative_humidity is None else np.clip(np.array(indoor_relative_humidity, dtype = 'float32') + NoiseUtils.generate_gaussian_noise(indoor_relative_humidity, self.noise_std, random_state=noise_random_state),0,100)
        self.occupant_count = np.zeros(len(solar_generation), dtype='float32') if occupant_count is None else np.array(occupant_count, dtype='float32')
        self.indoor_dry_bulb_temperature_cooling_set_point = np.zeros(len(solar_generation), dtype='float32') if indoor_dry_bulb_temperature_cooling_set_point is None else np.array(indoor_dry_bulb_temperature_cooling_set_point, dtype='float32')
        self.indoor_dry_bulb_temperature_heating_set_point = np.zeros(len(solar_generation), dtype='float32') if indoor_dry_bulb_temperature_heating_set_point is None else np.array(indoor_dry_bulb_temperature_heating_set_point, dtype='float32')
        # A missing set-point column defaults to 0 C for the physics and the observations. The comfort KPIs
        # cannot judge comfort against that default, so they report such a building as not evaluated.
        self.set_point_data_available = (
            indoor_dry_bulb_temperature_cooling_set_point is not None
            and indoor_dry_bulb_temperature_heating_set_point is not None
        )
        self.power_outage = np.zeros(len(solar_generation), dtype='float32') if power_outage is None else np.array(power_outage, dtype='float32')
        self.comfort_band = np.zeros(len(solar_generation), dtype='float32') + self.DEFUALT_COMFORT_BAND if comfort_band is None else np.array(comfort_band, dtype='float32')

        # set controlled variable defaults
        self.indoor_dry_bulb_temperature_without_control = self.indoor_dry_bulb_temperature.copy() 
        self.cooling_demand_without_control = self.cooling_demand.copy()
        self.heating_demand_without_control = self.heating_demand.copy()
        self.dhw_demand_without_control = self.dhw_demand.copy()
        self.non_shiftable_load_without_control = self.non_shiftable_load.copy()
        self.indoor_relative_humidity_without_control = self.indoor_relative_humidity.copy()
        self.indoor_dry_bulb_temperature_cooling_set_point_without_control = self.indoor_dry_bulb_temperature_cooling_set_point.copy()
        self.indoor_dry_bulb_temperature_heating_set_point_without_control = self.indoor_dry_bulb_temperature_heating_set_point.copy()

        if hvac_mode is None:
            hvac_mode = np.zeros(len(solar_generation), dtype='int32') + 1 
        
        else:
            unique = list(set(hvac_mode))

            for i in range(4):
                try:
                    unique.remove(i)
                except ValueError:
                    pass

            assert len(unique) == 0, f'Invalid hvac_mode values were found: {unique}. '\
                'Valid values are 0, 1, 2, 3 to indicate off, cooling mode, heating mode, and automatic mode.'
            
        self.hvac_mode = np.array(hvac_mode, dtype='int32')

class LogisticRegressionOccupantParameters(TimeSeriesData):
    def __init__(self, a_increase: Iterable[float], b_increase: Iterable[float], a_decrease: Iterable[float], b_decrease: Iterable[float], start_time_step: int = None, end_time_step: int = None):
        super().__init__(start_time_step=start_time_step, end_time_step=end_time_step)
        self.a_increase = np.array(a_increase, dtype='float32')
        self.b_increase = np.array(b_increase, dtype='float32')
        self.a_decrease = np.array(a_decrease, dtype='float32')
        self.b_decrease = np.array(b_decrease, dtype='float32')
        self.occupant_interaction_indoor_dry_bulb_temperature_set_point_delta = np.zeros(len(self.a_increase), dtype='float32')
        self.occupant_interaction_indoor_dry_bulb_temperature_set_point_delta_without_control = np.zeros(len(self.a_increase), dtype='float32')

class Weather(TimeSeriesData):
    """`Building` `weather` data class.

    Parameters
    ----------
    outdoor_dry_bulb_temperature : np.array
        Outdoor dry bulb temperature time series in [C].
    outdoor_relative_humidity : np.array
        Outdoor relative humidity time series in [%].
    diffuse_solar_irradiance : np.array
        Diffuse solar irradiance time series in [W/m^2].
    direct_solar_irradiance : np.array
        Direct solar irradiance time series in [W/m^2].
    outdoor_dry_bulb_temperature_predicted_1 : np.array
        Outdoor dry bulb temperature `n` hours ahead prediction time series in [C]. `n` can be any number of hours and is typically 6 hours in existing datasets.
    outdoor_dry_bulb_temperature_predicted_2 : np.array
        Outdoor dry bulb temperature `n` hours ahead prediction time series in [C]. `n` can be any number of hours and is typically 12 hours in existing datasets.
    outdoor_dry_bulb_temperature_predicted_3 : np.array
        Outdoor dry bulb temperature `n` hours ahead prediction time series in [C]. `n` can be any number of hours and is typically 24 hours in existing datasets.
    outdoor_relative_humidity_predicted_1 : np.array
        Outdoor relative humidity `n` hours ahead prediction time series in [%]. `n` can be any number of hours and is typically 6 hours in existing datasets.
    outdoor_relative_humidity_predicted_2 : np.array
        Outdoor relative humidity `n` hours ahead prediction time series in [%]. `n` can be any number of hours and is typically 12 hours in existing datasets.
    outdoor_relative_humidity_predicted_3 : np.array
        Outdoor relative humidity `n` hours ahead prediction time series in [%]. `n` can be any number of hours and is typically 24 hours in existing datasets.
    diffuse_solar_irradiance_predicted_1 : np.array
        Diffuse solar irradiance `n` hours ahead prediction time series in [W/m^2]. `n` can be any number of hours and is typically 6 hours in existing datasets.
    diffuse_solar_irradiance_predicted_2 : np.array
        Diffuse solar irradiance `n` hours ahead prediction time series in [W/m^2]. `n` can be any number of hours and is typically 12 hours in existing datasets.
    diffuse_solar_irradiance_predicted_3 : np.array
        Diffuse solar irradiance `n` hours ahead prediction time series in [W/m^2]. `n` can be any number of hours and is typically 24 hours in existing datasets.
    direct_solar_irradiance_predicted_1 : np.array
        Direct solar irradiance `n` hours ahead prediction time series in [W/m^2]. `n` can be any number of hours and is typically 6 hours in existing datasets.
    direct_solar_irradiance_predicted_2 : np.array
        Direct solar irradiance `n` hours ahead prediction time series in [W/m^2]. `n` can be any number of hours and is typically 12 hours in existing datasets.
    direct_solar_irradiance_predicted_3 : np.array
        Direct solar irradiance `n` hours ahead prediction time series in [W/m^2]. `n` can be any number of hours and is typically 24 hours in existing datasets.
    start_time_step: int, optional
        Time step to start reading variables.
    end_time_step: int, optional
         Time step to end reading variables.
    """

    def __init__(
        self, outdoor_dry_bulb_temperature: Iterable[float], outdoor_relative_humidity: Iterable[float], diffuse_solar_irradiance: Iterable[float], direct_solar_irradiance: Iterable[float], 
        outdoor_dry_bulb_temperature_predicted_1: Iterable[float], outdoor_dry_bulb_temperature_predicted_2: Iterable[float], outdoor_dry_bulb_temperature_predicted_3: Iterable[float],
        outdoor_relative_humidity_predicted_1: Iterable[float], outdoor_relative_humidity_predicted_2: Iterable[float], outdoor_relative_humidity_predicted_3: Iterable[float],
        diffuse_solar_irradiance_predicted_1: Iterable[float], diffuse_solar_irradiance_predicted_2: Iterable[float], diffuse_solar_irradiance_predicted_3: Iterable[float],
        direct_solar_irradiance_predicted_1: Iterable[float], direct_solar_irradiance_predicted_2: Iterable[float], direct_solar_irradiance_predicted_3: Iterable[float], start_time_step: int = None, end_time_step: int = None, noise_std: float = 0.0,
        noise_seed=None,
        noise_start_index=0,
    ):
        super().__init__(start_time_step=start_time_step, end_time_step=end_time_step)
        self.noise_std = noise_std
        from citylearn.utilities import IndexedNoise
        noise_random_state = None if noise_seed is None else IndexedNoise(noise_seed, noise_start_index)
        # Add stochastic behavior by adding Gaussian noise to the data. The calls keep their order, which fixes
        # the noise of each series. Humidity stays within [0, 100] %; irradiance stays >= 0 and zero at night.
        humidity = dict(lower=0.0, upper=100.0)
        irradiance = dict(lower=0.0, zero_stays_zero=True)
        self.outdoor_dry_bulb_temperature = add_robustness_noise(outdoor_dry_bulb_temperature, self.noise_std, noise_random_state)
        self.outdoor_relative_humidity = add_robustness_noise(outdoor_relative_humidity, self.noise_std, noise_random_state, **humidity)
        self.diffuse_solar_irradiance = add_robustness_noise(diffuse_solar_irradiance, self.noise_std, noise_random_state, **irradiance)
        self.direct_solar_irradiance = add_robustness_noise(direct_solar_irradiance, self.noise_std, noise_random_state, **irradiance)

        # Predicted weather values (could also introduce noise here)
        self.outdoor_dry_bulb_temperature_predicted_1 = add_robustness_noise(outdoor_dry_bulb_temperature_predicted_1, self.noise_std, noise_random_state)
        self.outdoor_dry_bulb_temperature_predicted_2 = add_robustness_noise(outdoor_dry_bulb_temperature_predicted_2, self.noise_std, noise_random_state)
        self.outdoor_dry_bulb_temperature_predicted_3 = add_robustness_noise(outdoor_dry_bulb_temperature_predicted_3, self.noise_std, noise_random_state)
        
       

        self.outdoor_relative_humidity_predicted_1 = add_robustness_noise(outdoor_relative_humidity_predicted_1, self.noise_std, noise_random_state, **humidity)
        self.outdoor_relative_humidity_predicted_2 = add_robustness_noise(outdoor_relative_humidity_predicted_2, self.noise_std, noise_random_state, **humidity)
        self.outdoor_relative_humidity_predicted_3 = add_robustness_noise(outdoor_relative_humidity_predicted_3, self.noise_std, noise_random_state, **humidity)

        self.diffuse_solar_irradiance_predicted_1 = add_robustness_noise(diffuse_solar_irradiance_predicted_1, self.noise_std, noise_random_state, **irradiance)
        self.diffuse_solar_irradiance_predicted_2 = add_robustness_noise(diffuse_solar_irradiance_predicted_2, self.noise_std, noise_random_state, **irradiance)
        self.diffuse_solar_irradiance_predicted_3 = add_robustness_noise(diffuse_solar_irradiance_predicted_3, self.noise_std, noise_random_state, **irradiance)

        self.direct_solar_irradiance_predicted_1 = add_robustness_noise(direct_solar_irradiance_predicted_1, self.noise_std, noise_random_state, **irradiance)
        self.direct_solar_irradiance_predicted_2 = add_robustness_noise(direct_solar_irradiance_predicted_2, self.noise_std, noise_random_state, **irradiance)
        self.direct_solar_irradiance_predicted_3 = add_robustness_noise(direct_solar_irradiance_predicted_3, self.noise_std, noise_random_state, **irradiance)



class Pricing(TimeSeriesData):
    """`Building` `pricing` data class.

    Parameters
    ----------
    electricity_pricing : np.array
        Electricity pricing time series in [$/kWh].
    electricity_pricing_predicted_1 : np.array
        Electricity pricing `n` hours ahead prediction time series in [$/kWh]. `n` can be any number of hours and is typically 1 or 6 hours in existing datasets.
    electricity_pricing_predicted_2 : np.array
        Electricity pricing `n` hours ahead prediction time series in [$/kWh]. `n` can be any number of hours and is typically 2 or 12 hours in existing datasets.
    electricity_pricing_predicted_3 : np.array
        Electricity pricing `n` hours ahead prediction time series in [$/kWh]. `n` can be any number of hours and is typically 3 or 24 hours in existing datasets.
    start_time_step: int, optional
        Time step to start reading variables.
    end_time_step: int, optional
         Time step to end reading variables.
    """

    def __init__(
        self, electricity_pricing: Iterable[float], electricity_pricing_predicted_1: Iterable[float], electricity_pricing_predicted_2: Iterable[float], 
        electricity_pricing_predicted_3: Iterable[float], start_time_step: int = None, end_time_step: int = None, noise_std: float = 0.0,
        noise_seed=None,
        noise_start_index=0,
    ):
        super().__init__(start_time_step=start_time_step, end_time_step=end_time_step)
        self.noise_std = noise_std
        from citylearn.utilities import IndexedNoise
        noise_random_state = None if noise_seed is None else IndexedNoise(noise_seed, noise_start_index)
        self.electricity_pricing = np.array(electricity_pricing, dtype='float32') + NoiseUtils.generate_gaussian_noise(electricity_pricing, self.noise_std, random_state=noise_random_state)
        self.electricity_pricing_predicted_1 = np.array(electricity_pricing_predicted_1, dtype='float32') + NoiseUtils.generate_gaussian_noise(electricity_pricing_predicted_1, self.noise_std, random_state=noise_random_state)
        self.electricity_pricing_predicted_2 = np.array(electricity_pricing_predicted_2, dtype='float32') + NoiseUtils.generate_gaussian_noise(electricity_pricing_predicted_2, self.noise_std, random_state=noise_random_state)
        self.electricity_pricing_predicted_3 = np.array(electricity_pricing_predicted_3, dtype='float32') + NoiseUtils.generate_gaussian_noise(electricity_pricing_predicted_3, self.noise_std, random_state=noise_random_state)

    def as_dict(self, time_step) -> dict:
        """Return a dictionary representation of the current pricing data.
        
        Returns
        -------
        dict
            Dictionary containing current electricity pricing and predictions,
            with keys matching the class attribute names.
        """
        return {
            'electricity_pricing-$/kWh': self.electricity_pricing[time_step],
            'electricity_pricing_predicted_1-$/kWh': self.electricity_pricing_predicted_1[time_step],
            'electricity_pricing_predicted_2-$/kWh': self.electricity_pricing_predicted_2[time_step],
            'electricity_pricing_predicted_3-$/kWh': self.electricity_pricing_predicted_3[time_step],
        } 

class CarbonIntensity(TimeSeriesData):
    """`Building` `carbon_intensity` data class.

    Parameters
    ----------
    carbon_intensity : np.array
        Grid carbon emission rate time series in [kg_co2/kWh].
    start_time_step: int, optional
        Time step to start reading variables.
    end_time_step: int, optional
         Time step to end reading variables.
    """

    def __init__(self, carbon_intensity: Iterable[float], start_time_step: int = None, end_time_step: int = None, noise_std: float = 0.0,
        noise_seed=None,
        noise_start_index=0,
    ):
        self.noise_std = noise_std
        from citylearn.utilities import IndexedNoise
        noise_random_state = None if noise_seed is None else IndexedNoise(noise_seed, noise_start_index)
        super().__init__(start_time_step=start_time_step, end_time_step=end_time_step)
        self.carbon_intensity = add_robustness_noise(carbon_intensity, self.noise_std, noise_random_state, lower=0.0)

class ChargerTripEnergySource(NamedTuple):
    """Physical source context for validating trip events in a simulation window."""

    filepath: str
    source_start: int
    first_row: int
    previous: Optional[tuple]
    source_rows: Optional[Mapping[int, tuple]] = None


class ChargerSimulation(TimeSeriesData):
    """Charger-centric electric vehicle simulation data class.

    This class models the charging schedule of electric vehicles from the perspective
    of a specific charger, with one entry per timestep indicating the state of a connected or incoming EV.

    Attributes
    ----------
    electric_vehicle_charger_state : np.array
        State of the electric vehicle:
            1: 'Parked, plugged in, and ready to charge'
            2: 'Incoming to a charger'
            3: 'Commuting (vehicle is away)'
    electric_vehicle_id : np.array
        Identifier for the electric vehicle.
    electric_vehicle_session_id : np.array
        Identifier for the charging session. This remains distinct from the EV
        identifier because the same vehicle may begin a new session without an
        intervening disconnected charger row.
    electric_vehicle_departure_time : np.array
        Number of time steps expected until the EV departs from the charger (only for state 1).
        Defaults to -1 when not present.
    electric_vehicle_required_soc_departure : np.array
        Target SOC percentage required for the EV at departure time (only for state 1),
        normalized to the [0, 1] range and with added Gaussian noise if provided.
        Defaults to -1.0 when not present.
    electric_vehicle_estimated_arrival_time : np.array
        Number of time steps expected until the EV arrives at the charger (only for state 2).
        Defaults to -1 when not present.
    electric_vehicle_estimated_soc_arrival : np.array
        Estimated SOC percentage at the time of arrival to the charger (only for state 2),
        normalized to the [0, 1] range and with optional Gaussian noise.
        Defaults to -1.0 when not present.
    electric_vehicle_trip_energy_kwh : np.array, optional
        Signed net battery energy used on the trip before a connection, in kWh.
        Values can occur only at the start of a session. Missing values use the ordinary arrival SOC rules.
    soc_unit : str or Mapping[str, str]
        Unit of the SOC columns, ``'percent'`` or ``'fraction'``, for both columns or per column
        name. ``None`` (default) infers it once per column: percent if any valid value is above 1.
        The schema loader infers it from the whole column of the file.
    """

    def __init__(
        self,
        electric_vehicle_charger_state: Iterable[int],
        electric_vehicle_id: Iterable[str],
        electric_vehicle_departure_time: Iterable[float],
        electric_vehicle_required_soc_departure: Iterable[float],
        electric_vehicle_estimated_arrival_time: Iterable[float],
        electric_vehicle_estimated_soc_arrival: Iterable[float],
        electric_vehicle_session_id: Iterable[str] = None,
        start_time_step: int = None,
        end_time_step: int = None,
        noise_std: float = 1.0,
        noise_seed=None,
        noise_start_index=0,
        soc_unit: Union[str, Mapping[str, str]] = None,
        electric_vehicle_trip_energy_kwh: Iterable[float] = None,
        trip_energy_source: Optional[ChargerTripEnergySource] = None,
    ):
        """Initialize ChargerSchedule from charger-centric EV CSV input."""
        super().__init__(start_time_step=start_time_step, end_time_step=end_time_step)

        self.noise_std = noise_std
        from citylearn.utilities import IndexedNoise
        noise_random_state = None if noise_seed is None else IndexedNoise(noise_seed, noise_start_index)

        default_time_value = -1
        default_soc_value = -1.0

        # One unit per SOC column (#368), not per value.
        soc_columns = {
            'electric_vehicle_required_soc_departure': electric_vehicle_required_soc_departure,
            'electric_vehicle_estimated_soc_arrival': electric_vehicle_estimated_soc_arrival,
        }
        declared = dict(soc_unit) if isinstance(soc_unit, Mapping) else {c: soc_unit for c in soc_columns}
        self._soc_units = {}

        for column, values in soc_columns.items():
            unit = declared.get(column)
            unit = self._resolve_soc_unit(unit, path=f'soc_unit[{column!r}]')
            self._soc_units[column] = (
                self._soc_series_unit(values, default_soc_value=default_soc_value) if unit is None else unit
            )

        # A blank cell makes pandas read the column as floats (1.0, 2.0, NaN), so parse numbers, not digit
        # strings. Anything that is not a non-negative integer is no state (NaN).
        charger_state = pd.to_numeric(pd.Series(electric_vehicle_charger_state, dtype=object), errors='coerce')
        charger_state = charger_state.where((charger_state >= 0) & (charger_state == np.floor(charger_state)))
        self.electric_vehicle_charger_state = charger_state.to_numpy(dtype='float32')

        self.electric_vehicle_id = np.array(electric_vehicle_id, dtype=object)
        self.electric_vehicle_session_id = np.array(
            [""] * len(self.electric_vehicle_id)
            if electric_vehicle_session_id is None
            else electric_vehicle_session_id,
            dtype=object,
        )


        departure_time_arr = np.array(electric_vehicle_departure_time, dtype='float32')
        self.electric_vehicle_departure_time = np.where(
            np.isnan(departure_time_arr), default_time_value, departure_time_arr
        ).astype('int32')

        arrival_time_arr = np.array(electric_vehicle_estimated_arrival_time, dtype='float32')
        self.electric_vehicle_estimated_arrival_time = np.where(
            np.isnan(arrival_time_arr), default_time_value, arrival_time_arr
        ).astype('int32')

        self.electric_vehicle_required_soc_departure = self._normalize_soc_series(
            electric_vehicle_required_soc_departure,
            default_soc_value=default_soc_value,
            noise_std=self.noise_std,
            random_state=noise_random_state,
            unit=self._soc_units['electric_vehicle_required_soc_departure'],
        )

        self.electric_vehicle_estimated_soc_arrival = self._normalize_soc_series(
            electric_vehicle_estimated_soc_arrival,
            default_soc_value=default_soc_value,
            noise_std=self.noise_std,
            random_state=noise_random_state,
            unit=self._soc_units['electric_vehicle_estimated_soc_arrival'],
        )

        self._set_trip_energy(electric_vehicle_trip_energy_kwh, trip_energy_source)
        # Arrival SOC, by loaded row of the connection, that the file gives only before the loaded rows. The loader
        # sets it. It is not written into the schedule, whose rows are observed as they are in the file.
        self._arrival_soc_before_window = {}

    @staticmethod
    def _normal_label(value: Any) -> Optional[str]:
        if not isinstance(value, str):
            return None
        stripped = value.strip()
        return None if stripped.lower() in ('', 'nan') else stripped

    def _set_trip_energy(self, values: Optional[Iterable[float]], source: Optional[ChargerTripEnergySource]) -> None:
        self.trip_energy_vehicle_ids = frozenset()
        self.electric_vehicle_trip_energy_kwh = None
        if values is None:
            return

        def fail(reason: str, row: Optional[int] = None) -> None:
            location = ''
            if source is not None:
                location = f' in {source.filepath!r}'
                if row is not None:
                    location += f' at data row {source.source_start + row - source.first_row + 1}'
            elif row is not None:
                location = f' at data row {row + 1}'
            raise ValueError(f'electric_vehicle_trip_energy_kwh {reason}{location}.')

        dtype = getattr(values, 'dtype', None)
        if isinstance(dtype, np.dtype) and dtype.kind in 'iuf':
            trips = np.asarray(values, dtype='float64')
            recorded = ~np.isnan(trips)
        else:
            raw = pd.Series(values, dtype=object)
            blank = raw.isna() | raw.map(lambda value: isinstance(value, str) and not value.strip())
            non_real = raw.map(lambda value: isinstance(value, (bool, np.bool_, complex, np.complexfloating)))
            trips = pd.to_numeric(raw.mask(blank | non_real), errors='coerce').to_numpy(dtype='float64')
            recorded = ~blank.to_numpy()

        states = self._electric_vehicle_charger_state
        if trips.ndim != 1 or len(trips) != len(states):
            fail('must contain a finite number or a blank for each row')

        invalid = np.flatnonzero(recorded & ~np.isfinite(trips))
        if invalid.size:
            fail('must be a finite number or a blank', int(invalid[0]))

        ids = self._electric_vehicle_id
        sessions = self._electric_vehicle_session_id
        countdowns = self._electric_vehicle_departure_time

        def row_values(row: int) -> tuple:
            if source is not None and source.source_rows is not None:
                original = source.source_rows.get(row - source.first_row)
                if original is not None:
                    return original
            return states[row], ids[row], sessions[row], countdowns[row]

        normalized_ids = set()
        for index in np.flatnonzero(recorded):
            row = int(index)
            current = row_values(row)
            state, vehicle, _, _ = current
            norm_vehicle = self._normal_label(vehicle)
            if state != 1 or norm_vehicle is None:
                fail('requires a connected row with a vehicle ID', row)
            if source is not None and row == source.first_row:
                previous = source.previous
            else:
                previous = row_values(row - 1) if row > 0 else None
            if not self._trip_energy_session_start(previous, current):
                fail('requires the first connected row of a session', row)
            normalized_ids.add(norm_vehicle)

        self.electric_vehicle_trip_energy_kwh = trips
        self.trip_energy_vehicle_ids = frozenset(normalized_ids)

    @classmethod
    def _trip_energy_session_start(cls, previous: Optional[tuple], current: tuple) -> bool:
        """Whether a connected row with trip energy starts a new session in the trace."""
        if previous is None:
            return True

        previous_state, previous_vehicle, previous_session, previous_countdown = previous
        _, vehicle, session, countdown = current
        prev_v = cls._normal_label(previous_vehicle)
        curr_v = cls._normal_label(vehicle)
        if previous_state != 1 or prev_v is None or prev_v != curr_v:
            return True

        prev_s = cls._normal_label(previous_session)
        curr_s = cls._normal_label(session)
        if prev_s is not None and curr_s is not None:
            return curr_s != prev_s

        # Without session IDs on both rows, a new recorded trip after the last interval
        # starts a new visit when the prior countdown reached its final step.
        return bool(
            np.isfinite(previous_countdown)
            and np.isfinite(countdown)
            and 0 <= previous_countdown <= 1
            and countdown >= previous_countdown
        )

    @staticmethod
    def arrival_soc_index(
        charger_state: Iterable[float],
        electric_vehicle_id: Iterable[str],
        estimated_soc_arrival: Iterable[float],
        time_step: int,
        electric_vehicle_session_id: Iterable[str] = None,
    ) -> Union[int, None]:
        """Row whose estimated SOC initializes an EV that connects at `time_step`.

        The runtime arrival, the KPI arrival reference and the departure audit all use this row, so
        they agree on the SOC the EV starts the session with.

        The estimate is given on the incoming (state 2) rows before the connection, usually on the
        last one (`time_step` - 1). Some sessions give it only on an earlier incoming row, e.g. the
        row one step before arrival followed by a row without an estimate. When the previous row is
        incoming or away (state 2 or 3), the latest valid estimate is taken from `time_step` - 1 back
        through the contiguous incoming rows of the same EV and session. The search stops at a row of
        another EV and at an explicit session boundary, i.e. a row whose session ID differs from the
        one of the rows after it; a missing or empty session ID is not a boundary. When these rows hold
        no estimate, and always at the first step or after a connected or empty row, the `time_step`
        row itself is used. Returns `None` when no such row holds a value in [0, 1]; the EV then keeps
        its simulated SOC.
        """

        def valid(index: int) -> bool:
            if estimated_soc_arrival is None or not 0 <= index < len(estimated_soc_arrival):
                return False

            value = estimated_soc_arrival[index]
            return isinstance(value, (float, np.floating)) and 0.0 <= value <= 1.0

        def label(values: Iterable[str], index: int) -> Union[str, None]:
            value = values[index] if values is not None and 0 <= index < len(values) else None
            value = value.strip() if isinstance(value, str) else ''
            return None if value.lower() in ('', 'nan') else value

        time_step = int(time_step)
        fallback = time_step if valid(time_step) else None
        previous_state = (
            charger_state[time_step - 1]
            if charger_state is not None and 0 < time_step <= len(charger_state) else np.nan
        )

        if previous_state not in (2, 3):
            return fallback

        index = time_step - 1
        electric_vehicle = label(electric_vehicle_id, time_step)

        if electric_vehicle is not None and label(electric_vehicle_id, index) not in (None, electric_vehicle):
            return fallback

        session = label(electric_vehicle_session_id, time_step)

        while True:
            row_session = label(electric_vehicle_session_id, index)

            if row_session is not None:
                if session not in (None, row_session):
                    return fallback

                session = row_session

            if valid(index):
                return index

            if not (
                index > 0
                and charger_state[index] == 2
                and charger_state[index - 1] == 2
                and electric_vehicle_id is not None
                and electric_vehicle_id[index - 1] == electric_vehicle_id[index]
            ):
                return fallback

            index -= 1

    @classmethod
    def resolve_estimated_arrival_soc(
        cls,
        simulation: Any,
        time_step: int,
        states: Optional[Iterable[float]] = None,
        *,
        allow_pre_window: bool = True,
    ) -> Optional[float]:
        """Resolve estimated arrival SOC for ``time_step``, preserving pre-slice rows across episode boundaries.

        ``allow_pre_window`` also covers the value that the charger file gives before the loaded rows.
        """

        step = int(time_step)
        sim_dict = getattr(simulation, '__dict__', None) or {}
        start_offset = getattr(simulation, 'start_time_step', None)
        before_window = getattr(simulation, '_arrival_soc_before_window', None) if allow_pre_window else None

        if before_window and int(start_offset or 0) + step in before_window:
            return before_window[int(start_offset or 0) + step]

        full_states = sim_dict.get('_electric_vehicle_charger_state')
        full_est_soc = sim_dict.get('_electric_vehicle_estimated_soc_arrival')

        if (
            allow_pre_window
            and start_offset is not None
            and int(start_offset) > 0
            and full_states is not None
            and full_est_soc is not None
        ):
            global_step = int(start_offset) + step
            use_unsliced = 0 <= global_step < len(full_states)
            if use_unsliced and states is not None:
                try:
                    local_state = float(states[step])
                    global_state = float(full_states[global_step])
                    use_unsliced = (
                        (np.isnan(local_state) and np.isnan(global_state))
                        or local_state == global_state
                    )
                except (IndexError, TypeError, ValueError):
                    use_unsliced = False
            if use_unsliced:
                full_ev_ids = sim_dict.get('_electric_vehicle_id')
                full_session_ids = sim_dict.get('_electric_vehicle_session_id')
                idx = cls.arrival_soc_index(
                    full_states,
                    full_ev_ids,
                    full_est_soc,
                    global_step,
                    full_session_ids,
                )
                if idx is not None and 0 <= idx < len(full_est_soc):
                    return float(full_est_soc[idx])
                return None

        local_states = getattr(simulation, 'electric_vehicle_charger_state', None) if states is None else states
        local_est_soc = getattr(simulation, 'electric_vehicle_estimated_soc_arrival', None)
        idx = cls.arrival_soc_index(
            local_states,
            getattr(simulation, 'electric_vehicle_id', None),
            local_est_soc,
            step,
            getattr(simulation, 'electric_vehicle_session_id', None),
        )
        if idx is not None and local_est_soc is not None and 0 <= idx < len(local_est_soc):
            return float(local_est_soc[idx])
        return None

    # Units of the SOC columns of a charger file, see `_soc_series_unit`.
    _SOC_UNITS = ('percent', 'fraction')

    # SOC columns of a charger file; each has one unit.
    _SOC_COLUMNS = (
        'electric_vehicle_required_soc_departure',
        'electric_vehicle_estimated_soc_arrival',
        'electric_vehicle_current_soc',
    )

    # Margin above 1 still read as a fraction when the unit is inferred. It absorbs floating-point
    # rounding such as 1.0000000000000013 in a file written as fractions.
    _SOC_FRACTION_TOLERANCE = 1.0e-6

    @classmethod
    def _soc_series_unit(cls, *series: Iterable[float], default_soc_value: float = -1.0) -> str:
        """Unit of SOC values: ``'percent'`` if any valid value is above 1, else ``'fraction'``.

        Missing values (NaN, `default_soc_value` and negative sentinels) are ignored. The unit is
        decided once for all the values together, so a single value such as 1 (1 %) in a column written
        in percent is not read as 1.0 (100 %).
        """

        for values in series:
            if values is None:
                continue

            raw = cls._soc_float_values(values)
            valid = np.isfinite(raw) & (raw >= 0.0) & (raw != default_soc_value)

            if np.any(raw[valid] > 1.0 + cls._SOC_FRACTION_TOLERANCE):
                return 'percent'

        return 'fraction'

    @classmethod
    def _soc_fraction_values_in_percent(cls, values: Iterable[float], default_soc_value: float = -1.0) -> np.ndarray:
        """Valid values strictly between 0 and 1 of a series read as percent.

        A percent column normally has none: 1 (1 %) is its smallest non-zero value. Values such as 0.3
        suggest a fraction column that one stray value above 1 turned into percent.
        """

        raw = cls._soc_float_values(values)
        valid = np.isfinite(raw) & (raw != default_soc_value)
        return raw[valid & (raw > 0.0) & (raw < 1.0)]

    @staticmethod
    def _soc_float_values(values: Iterable[float]) -> np.ndarray:
        """SOC values as a flat float64 array; values that are not numbers become NaN.

        A numeric array, such as a column of a loaded file, is converted directly. Other values (strings,
        mixed objects, nullable columns with ``pd.NA``) go through ``pd.to_numeric``, which takes about a
        second per million values: on the 15 s datasets it made building an environment 4 s slower.
        """

        dtype = getattr(values, 'dtype', None)

        if isinstance(values, (np.ndarray, pd.Series)) and isinstance(dtype, np.dtype) and dtype.kind in 'biuf':
            return np.ravel(np.asarray(values)).astype('float64')

        raw = pd.to_numeric(pd.Series(np.ravel(np.asarray(values, dtype=object))), errors='coerce')
        return raw.to_numpy(dtype='float64')

    @classmethod
    def _resolve_soc_unit(cls, value: str = None, path: str = 'soc_unit') -> Union[str, None]:
        """Validate a declared SOC unit; ``None`` means the unit is inferred."""

        if value is None:
            return None

        unit = str(value).strip().lower()

        if unit not in cls._SOC_UNITS:
            raise ValueError(f'{path} must be one of {list(cls._SOC_UNITS)}, got {value!r}.')

        return unit

    @classmethod
    def normalize_soc_series(
        cls,
        values: Iterable[float],
        default_soc_value: float = -1.0,
        noise_std: float = 0.0,
        random_state=None,
    ) -> np.ndarray:
        """Normalize SOC inputs given as fractions or percentages to the [0, 1] range.

        The unit is decided once for the whole series: percent if any valid value is above 1, else
        fraction, so 1 in a percent series is 1 % and not 100 % (#368). NaN, `default_soc_value` and
        negative values are missing and become `default_soc_value`.
        """

        return cls._normalize_soc_series(
            values, default_soc_value=default_soc_value, noise_std=noise_std, random_state=random_state,
        )

    @classmethod
    def _normalize_soc_series(
        cls,
        values: Iterable[float],
        default_soc_value: float = -1.0,
        noise_std: float = 0.0,
        random_state=None,
        unit: str = None,
    ) -> np.ndarray:
        """:py:meth:`normalize_soc_series` with an explicit `unit`.

        ``'percent'`` divides every value by 100 and ``'fraction'`` keeps it. ``None`` infers the
        unit once for the whole series with :py:meth:`_soc_series_unit`.
        """

        raw = np.array(values, dtype='float32')
        raw = np.where(np.isnan(raw), default_soc_value, raw)
        normalized = np.full(raw.shape, float(default_soc_value), dtype='float32')
        valid = (raw != default_soc_value) & (raw >= 0.0)

        unit = cls._soc_series_unit(values, default_soc_value=default_soc_value) \
            if unit is None else cls._resolve_soc_unit(unit, path='unit')
        percent = valid if unit == 'percent' else np.zeros(raw.shape, dtype=bool)
        fraction = valid & ~percent

        normalized[fraction] = raw[fraction]
        normalized[percent] = raw[percent] / 100.0

        if noise_std:
            noise = NoiseUtils.generate_gaussian_noise(normalized, noise_std, random_state=random_state) / 100.0
            normalized[valid] = normalized[valid] + noise[valid]

        normalized[valid] = np.clip(normalized[valid], 0.0, 1.0)
        return normalized.astype('float32')

class EscalatorSimulation(TimeSeriesData):
    """Time series inputs for an escalator controlled at each simulation step.

    The model deliberately stays aggregate: passengers are a demand signal, not
    individual agents or queues.  This makes it suitable for energy-management
    experiments while preserving a traceable service KPI when an escalator is
    left in standby while passengers are expected.
    """

    REQUIRED_COLUMNS = {
        'time_step',
        'passengers_from_trains_15min',
        'background_pedestrians_15min',
        'passengers_expected_15min',
        'people_detected',
        'arriving_trains',
        'departing_trains',
        'minutes_to_next_train',
        'available',
    }

    @classmethod
    def from_dataframe(cls, dataframe: pd.DataFrame, source_label: str = None) -> 'EscalatorSimulation':
        """Validate and construct an escalator simulation from a CSV dataframe."""

        source_label = source_label or 'escalator'
        missing = cls.REQUIRED_COLUMNS.difference(dataframe.columns)
        if missing:
            raise ValueError(f'{source_label} is missing columns: {sorted(missing)}.')

        frame = dataframe.copy()
        numeric_columns = list(cls.REQUIRED_COLUMNS)
        for column in numeric_columns:
            frame[column] = pd.to_numeric(frame[column], errors='coerce')

        if frame[numeric_columns].isna().any().any() or not np.isfinite(frame[numeric_columns].to_numpy(dtype='float64')).all():
            raise ValueError(f'{source_label} contains non-finite values in required columns.')

        raw_steps = frame['time_step'].to_numpy(dtype='float64')
        if len(raw_steps) == 0 or not np.all(np.floor(raw_steps) == raw_steps):
            raise ValueError(f'{source_label}.time_step must contain contiguous non-negative integers.')
        time_steps = raw_steps.astype('int64')
        if int(time_steps[0]) < 0:
            raise ValueError(f'{source_label}.time_step must be non-negative.')
        expected_contiguous = np.arange(int(time_steps[0]), int(time_steps[0]) + len(frame), dtype='int64')
        padded_terminal = (
            len(frame) >= 2
            and int(time_steps[-1]) == int(time_steps[-2])
            and np.array_equal(
                time_steps[:-1],
                np.arange(int(time_steps[0]), int(time_steps[0]) + len(frame) - 1, dtype='int64'),
            )
        )
        if not (np.array_equal(time_steps, expected_contiguous) or padded_terminal):
            raise ValueError(f'{source_label}.time_step must be contiguous.')

        non_negative = (
            'passengers_from_trains_15min', 'background_pedestrians_15min',
            'passengers_expected_15min', 'arriving_trains', 'departing_trains',
            'minutes_to_next_train',
        )
        if (frame[list(non_negative)] < 0.0).any().any():
            raise ValueError(f'{source_label} has a negative demand, train-count or time-to-train value.')

        for column in ('people_detected', 'available'):
            values = frame[column].to_numpy(dtype='float64')
            if not np.isin(values, (0.0, 1.0)).all():
                raise ValueError(f'{source_label}.{column} must contain only 0 or 1.')

        expected = frame['passengers_from_trains_15min'] + frame['background_pedestrians_15min']
        if not np.allclose(
            frame['passengers_expected_15min'].to_numpy(dtype='float64'),
            expected.to_numpy(dtype='float64'), rtol=1.0e-5, atol=1.0e-4,
        ):
            raise ValueError(
                f'{source_label}.passengers_expected_15min must equal '
                'passengers_from_trains_15min + background_pedestrians_15min.'
            )

        instance = cls()
        for column in dataframe.columns:
            values = frame[column].to_numpy(copy=False)
            if column in ('people_detected', 'available', 'arriving_trains', 'departing_trains', 'time_step'):
                values = values.astype('int32')
            elif np.issubdtype(values.dtype, np.number):
                values = values.astype('float32')
            setattr(instance, column, values)
        return instance


class DeferrableApplianceSimulation:
    """Sparse deferrable-appliance cycle catalogue and flexibility schedule.

    Cycle profile energy values are always interpreted as kWh per simulation step.
    Schedule time fields are global simulation time-step indices.
    """

    PROFILE_REQUIRED_COLUMNS = {
        'profile_id',
        'duration_steps',
        'total_energy_kwh',
        'load_profile',
    }
    SCHEDULE_REQUIRED_COLUMNS = {
        'cycle_id',
        'profile_id',
        'earliest_start_time_step',
        'latest_start_time_step',
        'deadline_time_step',
        'priority',
        'must_run',
    }

    def __init__(
        self,
        *,
        cycle_profiles: Mapping[str, Mapping[str, Any]],
        flexibility_schedule: Iterable[Mapping[str, Any]],
        source_label: str = None,
    ):
        self.source_label = source_label or 'deferrable_appliance'
        self.cycle_profiles = dict(cycle_profiles)
        self.flexibility_schedule = list(flexibility_schedule)
        self._validate_announced_time_steps()
        self._validate_non_overlapping_schedule()

    @classmethod
    def from_dataframes(
        cls,
        *,
        cycle_profiles: pd.DataFrame,
        flexibility_schedule: pd.DataFrame,
        source_label: str = None,
    ) -> 'DeferrableApplianceSimulation':
        source_label = source_label or 'deferrable_appliance'
        missing_profiles = cls.PROFILE_REQUIRED_COLUMNS.difference(set(cycle_profiles.columns))
        if missing_profiles:
            raise ValueError(f'{source_label}.cycle_profiles is missing columns: {sorted(missing_profiles)}.')

        missing_schedule = cls.SCHEDULE_REQUIRED_COLUMNS.difference(set(flexibility_schedule.columns))
        if missing_schedule:
            raise ValueError(f'{source_label}.flexibility_schedule is missing columns: {sorted(missing_schedule)}.')

        profiles: Dict[str, Mapping[str, Any]] = {}
        for row_index, row in cycle_profiles.iterrows():
            profile_id = str(row['profile_id']).strip()
            if profile_id == '' or profile_id.lower() == 'nan':
                raise ValueError(f'{source_label}.cycle_profiles[{row_index}].profile_id is required.')
            if profile_id in profiles:
                raise ValueError(f"{source_label}.cycle_profiles contains duplicate profile_id '{profile_id}'.")

            load_profile = cls.parse_load_profile(row['load_profile'])
            if load_profile.size == 0:
                raise ValueError(f"{source_label}.cycle_profiles profile '{profile_id}' has an empty load_profile.")

            try:
                duration_steps = int(row['duration_steps'])
            except Exception as exc:
                raise ValueError(f"{source_label}.cycle_profiles profile '{profile_id}' duration_steps must be an integer.") from exc

            if duration_steps <= 0:
                raise ValueError(f"{source_label}.cycle_profiles profile '{profile_id}' duration_steps must be > 0.")
            if duration_steps != int(load_profile.size):
                raise ValueError(
                    f"{source_label}.cycle_profiles profile '{profile_id}' duration_steps={duration_steps} "
                    f"does not match load_profile length={load_profile.size}."
                )

            try:
                total_energy = float(row['total_energy_kwh'])
            except Exception as exc:
                raise ValueError(f"{source_label}.cycle_profiles profile '{profile_id}' total_energy_kwh must be numeric.") from exc

            if not np.isfinite(total_energy) or total_energy < 0.0:
                raise ValueError(f"{source_label}.cycle_profiles profile '{profile_id}' total_energy_kwh must be finite and >= 0.")

            profile_sum = float(np.sum(load_profile))
            if abs(profile_sum - total_energy) > max(1.0e-6, 1.0e-5 * max(abs(total_energy), 1.0)):
                raise ValueError(
                    f"{source_label}.cycle_profiles profile '{profile_id}' total_energy_kwh={total_energy} "
                    f"does not match load_profile sum={profile_sum}."
                )

            profiles[profile_id] = {
                'profile_id': profile_id,
                'duration_steps': duration_steps,
                'total_energy_kwh': total_energy,
                'load_profile': load_profile.astype('float32'),
            }

        schedule = []
        seen_cycle_ids = set()
        for row_index, row in flexibility_schedule.iterrows():
            cycle_id = str(row['cycle_id']).strip()
            if cycle_id == '' or cycle_id.lower() == 'nan':
                raise ValueError(f'{source_label}.flexibility_schedule[{row_index}].cycle_id is required.')
            if cycle_id in seen_cycle_ids:
                raise ValueError(f"{source_label}.flexibility_schedule contains duplicate cycle_id '{cycle_id}'.")
            seen_cycle_ids.add(cycle_id)

            profile_id = str(row['profile_id']).strip()
            if profile_id not in profiles:
                raise ValueError(
                    f"{source_label}.flexibility_schedule cycle '{cycle_id}' references unknown profile_id '{profile_id}'."
                )
            profile = profiles[profile_id]

            try:
                earliest = int(row['earliest_start_time_step'])
                latest = int(row['latest_start_time_step'])
                deadline = int(row['deadline_time_step'])
            except Exception as exc:
                raise ValueError(
                    f"{source_label}.flexibility_schedule cycle '{cycle_id}' time-step fields must be integers."
                ) from exc

            if earliest < 0 or latest < 0 or deadline < 0:
                raise ValueError(f"{source_label}.flexibility_schedule cycle '{cycle_id}' time-step fields must be >= 0.")
            if earliest > latest:
                raise ValueError(
                    f"{source_label}.flexibility_schedule cycle '{cycle_id}' earliest_start_time_step "
                    f"cannot be greater than latest_start_time_step."
                )
            if latest + int(profile['duration_steps']) - 1 > deadline:
                raise ValueError(
                    f"{source_label}.flexibility_schedule cycle '{cycle_id}' cannot finish by deadline when "
                    f"started at latest_start_time_step."
                )

            raw_announced = row['announced_time_step'] if 'announced_time_step' in flexibility_schedule.columns else None
            if raw_announced is None or pd.isna(raw_announced) or str(raw_announced).strip() == '':
                announced = earliest
            else:
                try:
                    announced = int(raw_announced)
                except Exception as exc:
                    raise ValueError(
                        f"{source_label}.flexibility_schedule cycle '{cycle_id}' announced_time_step must be an integer."
                    ) from exc
                if announced < 0:
                    raise ValueError(
                        f"{source_label}.flexibility_schedule cycle '{cycle_id}' announced_time_step must be >= 0."
                    )
                if announced > earliest:
                    raise ValueError(
                        f"{source_label}.flexibility_schedule cycle '{cycle_id}' announced_time_step "
                        f"cannot be greater than earliest_start_time_step."
                    )

            try:
                priority = float(row['priority'])
            except Exception as exc:
                raise ValueError(f"{source_label}.flexibility_schedule cycle '{cycle_id}' priority must be numeric.") from exc
            if not np.isfinite(priority):
                raise ValueError(f"{source_label}.flexibility_schedule cycle '{cycle_id}' priority must be finite.")

            schedule.append({
                'cycle_id': cycle_id,
                'profile_id': profile_id,
                'announced_time_step': announced,
                'earliest_start_time_step': earliest,
                'latest_start_time_step': latest,
                'deadline_time_step': deadline,
                'priority': float(np.clip(priority, 0.0, 1.0)),
                'must_run': parse_bool(row['must_run'], default=True, path=f'{source_label}.flexibility_schedule.{cycle_id}.must_run'),
                'duration_steps': int(profile['duration_steps']),
                'total_energy_kwh': float(profile['total_energy_kwh']),
                'load_profile': profile['load_profile'],
            })

        schedule.sort(key=lambda item: (item['earliest_start_time_step'], item['latest_start_time_step'], item['cycle_id']))
        return cls(cycle_profiles=profiles, flexibility_schedule=schedule, source_label=source_label)

    @staticmethod
    def parse_load_profile(profile) -> np.ndarray:
        if profile is None:
            return np.array([], dtype='float32')

        if isinstance(profile, (list, tuple, np.ndarray)):
            try:
                values = np.array(profile, dtype='float32').flatten()
            except (TypeError, ValueError):
                return np.array([], dtype='float32')
        else:
            text = str(profile).strip()
            if text == '' or text.lower() in {'nan', 'none'} or text == '-1':
                return np.array([], dtype='float32')
            try:
                parsed = ast.literal_eval(text)
            except (SyntaxError, ValueError):
                return np.array([], dtype='float32')
            if np.isscalar(parsed):
                parsed = [parsed]
            try:
                values = np.array(parsed, dtype='float32').flatten()
            except (TypeError, ValueError):
                return np.array([], dtype='float32')

        if values.size == 0:
            return np.array([], dtype='float32')

        values = values[np.isfinite(values)]
        if values.size == 0 or np.any(values < 0.0):
            return np.array([], dtype='float32')

        return values.astype('float32')

    def _validate_announced_time_steps(self):
        for cycle in self.flexibility_schedule:
            raw_announced = cycle.get('announced_time_step')
            if raw_announced is None:
                continue
            cycle_id = cycle.get('cycle_id', '?')
            try:
                announced = int(raw_announced)
            except Exception as exc:
                raise ValueError(
                    f"{self.source_label}.flexibility_schedule cycle '{cycle_id}' announced_time_step must be an integer."
                ) from exc
            earliest = int(cycle['earliest_start_time_step'])
            if announced < 0:
                raise ValueError(
                    f"{self.source_label}.flexibility_schedule cycle '{cycle_id}' announced_time_step must be >= 0."
                )
            if announced > earliest:
                raise ValueError(
                    f"{self.source_label}.flexibility_schedule cycle '{cycle_id}' announced_time_step "
                    f"cannot be greater than earliest_start_time_step."
                )

    def _validate_non_overlapping_schedule(self):
        previous = None
        for cycle in self.flexibility_schedule:
            if previous is not None and int(cycle['earliest_start_time_step']) <= int(previous['deadline_time_step']):
                raise ValueError(
                    f"{self.source_label}.flexibility_schedule has overlapping cycles for one appliance: "
                    f"'{previous['cycle_id']}' and '{cycle['cycle_id']}'."
                )
            previous = cycle

class WashingMachineSimulation(TimeSeriesData):
    """Washing Machine Simulation data class.

    Attributes
    ----------
    day_type : np.array
        Type of the day (e.g., weekday/weekend).
    hour : np.array
        Hour of the day when the washing machine is scheduled.
    start_time_step : np.array
        Start time step of the washing machine usage.
    end_time_step : np.array
        End time step of the washing machine usage.
    load_profile : np.array
        List of power consumption values during the washing machine's cycle.
    """

    def __init__(
            self,
            day_type: Iterable[int],
            hour: Iterable[int],
            wm_start_time_step: Iterable[int],
            wm_end_time_step: Iterable[int],
            load_profile: Iterable[str],
            start: int = None,
            end: int = None
    ):
        """Initialize WashingMachineSimulation."""
        super().__init__(start_time_step=start, end_time_step=end)

        default_time_value = -1

        self.day_type = np.array(day_type, dtype='int32')
        self.hour = np.array(hour, dtype='int32')

        start_time_step_arr = np.array(wm_start_time_step, dtype=float)
        end_time_step_arr = np.array(wm_end_time_step, dtype=float)
        

        self.wm_start_time_step = np.where(np.isnan(start_time_step_arr), default_time_value, start_time_step_arr).astype('int32')
        self.wm_end_time_step = np.where(np.isnan(end_time_step_arr), default_time_value, end_time_step_arr).astype('int32')

        # Parse load_profile strings like '[10,20,30]' into lists of floats.
        empty_profile = np.array([], dtype=float)
        profile_cache = {}

        def parse_profile(profile_str):
            if profile_str is None:
                return empty_profile

            if isinstance(profile_str, (list, tuple, np.ndarray)):
                try:
                    return np.array(profile_str, dtype=float).flatten()
                except (TypeError, ValueError):
                    return empty_profile

            text = str(profile_str).strip()
            if text == '' or text.lower() in {'nan', 'none'} or text == '-1':
                return empty_profile

            cached = profile_cache.get(text)
            if cached is not None:
                return cached

            try:
                parsed = ast.literal_eval(text)
            except (SyntaxError, ValueError):
                return empty_profile

            if np.isscalar(parsed):
                try:
                    value = float(parsed)
                except (TypeError, ValueError):
                    return empty_profile

                if not np.isfinite(value) or value < 0.0:
                    return empty_profile

                values = np.array([value], dtype=float)
                profile_cache[text] = values
                return values

            try:
                values = np.array(parsed, dtype=float).flatten()
            except (TypeError, ValueError):
                return empty_profile

            values = values[np.isfinite(values)]
            values = values[values >= 0.0]
            profile_cache[text] = values
            return values

        self.load_profile = np.array([parse_profile(lp) for lp in load_profile], dtype=object)
