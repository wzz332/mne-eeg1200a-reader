# mne-eeg1200a-reader
A lightweight MNE extension that enables reading Nihon Kohden EEG-1200A files in Python.
# mne-eeg1200a-reader

A lightweight MNE extension for reading Nihon Kohden EEG-1200A files in Python.

## Overview
This repository contains a single module:

- `EEG1200A.py`

The file is intended to be placed at:

- `mne/io/nihon/EEG1200A.py`

and imported as:

```python
from mne.io.nihon.EEG1200A import (
    read_raw_nihon,
    _read_nihon_annotations,
    _read_nihon_header,
    _read_nihon_metadata,
    _read_21e_file,
    read_pnt,
)
```

## Purpose
- Enable Python-based loading of Nihon Kohden EEG-1200A recordings
- Integrate EEG-1200A data into MNE workflows (preprocessing, analysis, visualization)

## Requirements
- `mne` (use a version compatible with your local environment)

## Installation (Manual Placement)
1. Locate your installed MNE package directory.
2. Create the directory if needed: `mne/io/nihon/`
3. Copy `EEG1200A.py` to: `mne/io/nihon/EEG1200A.py`
4. Restart Python/Jupyter and import from `mne.io.nihon.EEG1200A`

## Quick Usage
```python
from mne.io.nihon.EEG1200A import read_raw_nihon

raw = read_raw_nihon("path/to/your_file.EEG", preload=True)
print(raw)
```

## Provenance and Acknowledgement
This implementation is a Python re-implementation of logic derived from:

- https://github.com/ttlabtuat/EEG2EDF_Matlab
- https://github.com/brainstorm-tools/brainstorm3

It is designed to support MNE-based workflows while keeping a lightweight single-file structure.

## Notes
- This project is an extension module for MNE workflows.
- Behavior and compatibility may vary across MNE versions.
- Verify parsing results on representative EEG-1200A datasets before production use.

## License
BSD-3-Clause
