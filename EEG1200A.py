# Authors: The MNE-Python contributors.
# Modified by: wangzhengze <wangzhengze@lglab.ac.cn>
# References:
#   - https://github.com/ttlabtuat/EEG2EDF_Matlab
#   - https://github.com/brainstorm-tools/brainstorm3
#   - https://github.com/mne-tools/mne-python
# License: BSD-3-Clause
# Copyright 2025 wangzhengze
# Copyright the MNE-Python contributors.

from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from ..._fiff.meas_info import create_info
from ..._fiff.utils import _mult_cal_one
from ...annotations import Annotations
from ...utils import _check_fname, fill_doc, logger, verbose, warn
from ..base import BaseRaw

def _ensure_path(fname):
    out = fname
    if not isinstance(out, Path):
        out = Path(out)
    return out

@fill_doc
def read_raw_nihon(fname, preload=False, verbose=None) -> "RawNihon":
    """Reader for an Nihon Kohden EEG file.

    Parameters
    ----------
    fname : path-like
        Path to the Nihon Kohden data file (``.EEG``).
    preload : bool
        If True, all data are loaded at initialization.
    %(verbose)s

    Returns
    -------
    raw : instance of RawNihon
        A Raw object containing Nihon Kohden data.
        See :class:`mne.io.Raw` for documentation of attributes and methods.

    See Also
    --------
    mne.io.Raw : Documentation of attributes and methods of RawNihon.
    """
    return RawNihon(fname, preload, verbose)


_valid_headers = [

    'EEG-1200A V01.00',  # only working for EEG-1200A V01.00
]
import struct
from datetime import datetime

def read_pnt(fname):
    """
    Read patient information from Nihon Kohden .PNT file
    :param fname: Path to the .PNT file (or base filename)
    :return: Dictionary containing patient information with the following format:
        {
            'patient_id': str,
            'name': str,
            'sex': str,
            'birthday': str,
            'start_date': str,  # Format: DD/MM/YYYY
            'start_time': str   # Format: HH:MM:SS
        }
    """
    fname = _ensure_path(fname)
    pnt_fname = fname.with_suffix(".PNT")
    result = {
        'patient_id': '',
        'name': '',
        'sex': '',
        'birthday': '',
        'start_date': '',
        'start_time': ''
    }
    
    try:
        with open(pnt_fname, 'rb') as f:
            # ===== 1. Read Patient ID =====
            f.seek(1540)  # Seek to the ID field offset
            # Read 10 bytes, decode, remove null characters and strip whitespace
            patient_id = f.read(10).decode('utf-8', errors='ignore').replace('\x00', '').strip()
            result['patient_id'] = patient_id

            # ===== 2. Read Patient Name =====
            f.seek(1582)
            name = f.read(20).decode('GBK', errors='ignore').replace('\x00', '').strip()
            result['name'] = name

            # ===== 3. Read Sex =====
            f.seek(1610)
            sex = f.read(6).decode('utf-8', errors='ignore').replace('\x00', '').strip()
            result['sex'] = sex

            # ===== 4. Read Birth Date =====
            f.seek(1632)
            birthday = f.read(10).decode('utf-8', errors='ignore').replace('\x00', '').strip()
            # Try to convert to standard date format DD/MM/YYYY
            try:
                if len(birthday) >= 8:
                    result['birthday'] = f"{birthday[4:6]}/{birthday[2:4]}/{birthday[0:4]}"
            except:
                pass  # Keep original string if conversion fails

            # ===== 5. Read Recording Date and Time =====
            f.seek(64)
            date_bytes = f.read(14)
            date_str = date_bytes.decode('utf-8', errors='ignore').strip()
            
            # Parse date string (format: %Y%m%d%H%M%S)
            if len(date_str) >= 14:
                try:
                    year = int(date_str[0:4])
                    month = int(date_str[4:6])
                    day = int(date_str[6:8])
                    hour = int(date_str[8:10])
                    minute = int(date_str[10:12])
                    second = int(date_str[12:14])
                    
                    result['start_date'] = f"{day:02d}/{month:02d}/{year:04d}"
                    result['start_time'] = f"{hour:02d}:{minute:02d}:{second:02d}"
                except ValueError as e:
                    print(f"Date parsing failed: {str(e)}")

    except FileNotFoundError:
        print(f"Error: File not found - {pnt_fname}")
    except Exception as e:
        print(f"Error reading file: {str(e)}")

    return result

def read_nihon_metadata(fname):
    """Read Nihon Kohden .PNT file and extract metadata."""
    metadata = {}
    fname = _ensure_path(fname)
    pnt_fname = fname.with_suffix(".PNT")
    
    # Check if .PNT file exists
    if not pnt_fname.exists():
        warn("No PNT file exists. Metadata will be blank")
        return metadata
    
    logger.info("Found PNT file, reading metadata.")
    
    # Open .PNT file and read content
    with open(pnt_fname, "rb") as fid:
        # Read file content
        byte_data = bytes.fromhex(fid.read().hex())
        try:
            ascii_str = byte_data.decode("utf-8", errors="ignore")
        except UnicodeDecodeError:
            ascii_str = byte_data.decode("latin1", errors="ignore")
        
        # Read file version
        fid.seek(0)
        version = np.fromfile(fid, "|S16", 1).astype("U16")[0]
        if version not in _valid_headers:
            raise ValueError(f"Not a valid Nihon Kohden PNT file ({version})")
        metadata["version"] = version

        # Read measurement date
        fid.seek(0x40)
        meas_str = np.fromfile(fid, "|S14", 1).astype("U14")[0]
        meas_date = datetime.strptime(meas_str, "%Y%m%d%H%M%S")
        meas_date = meas_date.replace(tzinfo=timezone.utc)
        metadata["meas_date"] = meas_date

    return metadata

def _read_nihon_metadata(fname):
    metadata = {}
    fname = _ensure_path(fname)
    pnt_fname = fname.with_suffix(".PNT")
    if not pnt_fname.exists():
        warn("No PNT file exists. Metadata will be blank")
        return metadata
    logger.info("Found PNT file, reading metadata.")
    with open(pnt_fname) as fid:
        version = np.fromfile(fid, "|S16", 1).astype("U16")[0]
        if version not in _valid_headers:
            raise ValueError(f"Not a valid Nihon Kohden PNT file ({version})")
        metadata["version"] = version

        # Read timestamp
        fid.seek(0x40)
        meas_str = np.fromfile(fid, "|S14", 1).astype("U14")[0]
        meas_date = datetime.strptime(meas_str, "%Y%m%d%H%M%S")
        meas_date = meas_date.replace(tzinfo=timezone.utc)
        metadata["meas_date"] = meas_date

    return metadata


_default_chan_labels = [
# "FZ",
# "CZ",
# "PZ",
# "E",
]
# _default_chan_labels += [f"X{i}" for i in range(1, 12)]
# _default_chan_labels += [f"NA{i}" for i in range(1, 6)]
_default_chan_labels += [f"DC{i:02}" for i in range(1, 33)]
# _default_chan_labels += ["BN1", "BN2", "Mark1", "Mark2"]
# _default_chan_labels += [f"NA{i}" for i in range(6, 28)]
# _default_chan_labels += ["X12/BP1", "X13/BP2", "X14/BP3", "X15/BP4"]
# _default_chan_labels += [f"X{i}" for i in range(16, 166)]
# _default_chan_labels += ["NA28", "Z"]

_encodings = ("utf-8", "latin1")


def _read_21e_file(fname):
    fname = _ensure_path(fname)
    e_fname = fname.with_suffix(".21E")
    _chan_labels = [x for x in _default_chan_labels]
    if e_fname.exists():
        # Read the 21E file and update the labels accordingly.
        logger.info("Found 21E file, reading channel names.")
        for enc in _encodings:
            try:
                with open(e_fname, encoding=enc) as fid:
                    keep_parsing = False
                    for line in fid:
                        if line.startswith("["):
                            if "ELECTRODE" in line or "REFERENCE" in line:
                                keep_parsing = True
                            else:
                                keep_parsing = False
                        elif keep_parsing is True:
                            idx, name = line.split("=")
                            idx = int(idx)
                            if idx >= len(_chan_labels):
                                n = idx - len(_chan_labels) + 1
                                _chan_labels.extend(["UNK"] * n)
                            _chan_labels[idx] = name.strip()
            except UnicodeDecodeError:
                pass
            else:
                break
        else:
            warn(
                f"Could not decode 21E file as one of {_encodings}; "
                f"Default channel names are chosen."
            )

    return _chan_labels

def _read_nihon_header(fname):
    # Read the Nihon Kohden EEG file header
    fname = _ensure_path(fname)
    _chan_labels = _read_21e_file(fname)
    header = {}
    logger.info(f"Reading header from {fname}")
   
    with open(fname) as fid:
        version = np.fromfile(fid, "|S16", 1).astype("U16")[0]
        print(version)
        
        if version in ["EEG-1200A V01.00"]:
            v = 1
        else:
            v = 0
        
        if version not in _valid_headers:
            raise ValueError(f"Not a valid Nihon Kohden EEG file ({version})")

        fid.seek(0x0081)
        control_block = np.fromfile(fid, "|S16", 1).astype("U16")[0]
        if control_block not in _valid_headers:
            raise ValueError(
                f"Not a valid Nihon Kohden EEG file (control block {version})"
            )

        fid.seek(0x17FE)
        waveform_sign = np.fromfile(fid, np.uint8, 1)[0]
        if waveform_sign != 1:
            raise ValueError("Not a valid Nihon Kohden EEG file (waveform block)")
        header["version"] = version
        fid.seek(0x0091)
        n_ctlblocks = np.fromfile(fid, np.uint8, 1)[0]
        header["n_ctlblocks"] = n_ctlblocks
        controlblocks = []
        fid.seek(0x03EE) 
        header['ext_address'] = np.fromfile(fid, dtype=np.uint32, count=1)[0]

        for i_ctl_block in range(n_ctlblocks):
            t_controlblock = {}
            fid.seek(0x0092 + i_ctl_block * 20)
            t_ctl_address = np.fromfile(fid, np.uint32, 1)[0]
            t_controlblock["address"] = t_ctl_address
            fid.seek(t_ctl_address + 17)
            n_datablocks = np.fromfile(fid, np.uint8, 1)[0]
            t_controlblock["n_datablocks"] = n_datablocks
            t_controlblock["datablocks"] = []
            #print(n_datablocks)

            for i_data_block in range(n_datablocks):
                t_datablock = {}
                fid.seek(t_ctl_address + i_data_block * 20 + 18)
                t_data_address = np.fromfile(fid, np.uint32, 1)[0]
                t_datablock["address"] = t_data_address
                #print(t_data_address)
                fid.seek(t_data_address + 0x26)
                t_n_channels = np.fromfile(fid, np.uint8, 1)[0].astype(np.int64)
                t_datablock["n_channels"] = t_n_channels + 1

                t_channels = []
                for i_ch in range(t_n_channels ):
                    fid.seek(t_data_address + 0x27 + (i_ch * 10))
                    t_idx = np.fromfile(fid, np.uint8, 1)[0]
                    t_channels.append(_chan_labels[t_idx])

                t_datablock["channels"] = t_channels 

                fid.seek(t_data_address + 0x1C)
                t_record_duration = np.fromfile(fid, np.uint32, 1)[0].astype(np.int64)
                t_datablock["duration"] = t_record_duration
                fid.seek(t_data_address + 0x1A)
                sfreq = np.fromfile(fid, np.uint16, 1)[0] & 0x3FFF
                t_datablock["sfreq"] = sfreq.astype(np.int64)

                t_datablock["n_samples"] = np.int64(t_record_duration * sfreq // 10)
                t_controlblock["datablocks"].append(t_datablock)

            if version == "EEG-1200A V01.00":
                if (n_ctlblocks > 1) | (i_data_block) > 1:
                    raise NotImplementedError(
                        "I dont know how to read more than one "
                        "control block for this type of file :("
                    )
                # Read extended block 2 address
                fid.seek(header["ext_address"] + 18, 0)
                extblock2_address = np.fromfile(fid, np.uint32, 1)[0]
                t_controlblock["extblock2_address"] = extblock2_address

                # Read extended block 3 address
                fid.seek(extblock2_address + 20, 0)
                extblock3_address = np.fromfile(fid, np.uint32, 1)[0]
                t_controlblock["datablocks"][0]["extblock3_address"] = extblock3_address

                # Read number of channels from extended block 3
                fid.seek(extblock3_address + 68, 0)
                t_n_channels = np.fromfile(fid, np.uint16, 1)[0]  #  +1 for STIM channel
                t_controlblock["datablocks"][0]["n_channels"] = t_n_channels +1
                # Read channel order from extended block 3
                t_channels = []
                for i_ch in range(t_n_channels):  # -1 because STIM channel is not listed
                    fid.seek(extblock3_address + 72 + (i_ch * 10), 0)
                    t_idx = np.fromfile(fid, np.uint16, 1)[0]
                    t_channels.append(_chan_labels[t_idx])
                t_channels.append("Events")  # Add STIM channel
                t_controlblock["datablocks"][0]["channels"] = t_channels 

                datastart = int(extblock3_address) + 72 + int(((t_n_channels)-1) * 10)
                fid.seek(0, 2)  
                dataend = int(fid.tell())
                data_bytes = dataend - datastart
                sample_size = int(t_n_channels +1) * 2
                num_samples = data_bytes // sample_size
                t_duration = np.int64( num_samples)//sfreq
                t_datablock["duration"]=t_duration
                t_datablock["n_samples"] = np.int64(t_duration * sfreq )
            controlblocks.append(t_controlblock)
        header["controlblocks"] = controlblocks
    # Now check that every data block has the same channels and sfreq
    chans = []
    sfreqs = []
    nsamples = []
    for t_ctl in header["controlblocks"]:
        for t_dtb in t_ctl["datablocks"]:
            chans.append(t_dtb["channels"])
            sfreqs.append(t_dtb["sfreq"])
            nsamples.append(t_dtb["n_samples"])
    for i_elem in range(1, len(chans)):
        if chans[0] != chans[i_elem]:
            raise ValueError("Channel names in datablocks do not match")
        if sfreqs[0] != sfreqs[i_elem]:
            raise ValueError("Sample frequency in datablocks do not match")
    header["ch_names"] = chans[0]
    header["sfreq"] = sfreqs[0]
    header["n_samples"] = np.sum(nsamples)
    # TODO: Support more than one controlblock and more than one datablock
    if header["n_ctlblocks"] != 1:
        raise NotImplementedError(
            "I dont know how to read more than one "
            "control block for this type of file :("
        )
    if header["controlblocks"][0]["n_datablocks"] > 1:
        datablocks = header["controlblocks"][0]["datablocks"]
        block_0 = datablocks[0]
        for t_block in datablocks[1:]:
            if block_0["n_channels"] != t_block["n_channels"]:
                raise ValueError(
                    "Cannot read NK file with different number of channels "
                    "in each datablock"
                )
            if block_0["channels"] != t_block["channels"]:
                raise ValueError(
                    "Cannot read NK file with different channels in each datablock"
                )
            if block_0["sfreq"] != t_block["sfreq"]:
                raise ValueError(
                    "Cannot read NK file with different sfreq in each datablock"
                )
    return header
""""
def _read_nihon_annotations(fname):
    fname = _ensure_path(fname)
    log_fname = fname.with_suffix(".LOG")
    if not log_fname.exists():
        warn("No LOG file exists. Annotations will not be read")
        return dict(onset=[], duration=[], description=[])
    logger.info("Found LOG file, reading events.")
    with open(log_fname) as fid:
        version = np.fromfile(fid, "|S16", 1).astype("U16")[0]
        if version not in _valid_headers:
            raise ValueError(f"Not a valid Nihon Kohden LOG file ({version})")

        fid.seek(0x91)
        n_logblocks = np.fromfile(fid, np.uint8, 1)[0]
        all_onsets = []
        all_descriptions = []
        for t_block in range(n_logblocks):
            fid.seek(0x92 + t_block * 20)
            t_blk_address = np.fromfile(fid, np.uint32, 1)[0]
            fid.seek(t_blk_address + 0x12)
            n_logs = np.fromfile(fid, np.uint8, 1)[0]
            fid.seek(t_blk_address + 0x14)
            t_logs = np.fromfile(fid, "|S45", n_logs)
            for t_log in t_logs:
                for enc in _encodings:
                    try:
                        t_log = t_log.decode(enc)
                    except UnicodeDecodeError:
                        pass
                    else:
                        break
                else:
                    warn(f"Could not decode log as one of {_encodings}")
                    continue
                t_desc = t_log[:20].strip("\x00")
                t_onset = datetime.strptime(t_log[20:26], "%H%M%S")
                t_onset = t_onset.hour * 3600 + t_onset.minute * 60 + t_onset.second
                all_onsets.append(t_onset)
                all_descriptions.append(t_desc)

        annots = dict(
            onset=all_onsets,
            duration=[0] * len(all_onsets),
            description=all_descriptions,
        )
    return annots
"""
def _read_nihon_annotations(fname):
    """Read annotations from Nihon Kohden .LOG file.
    
    Parameters
    ----------
    fname : path-like
        Path to the base filename (without .LOG extension).
        
    Returns
    -------
    dict
        Dictionary containing annotation data with keys:
        - 'onset': list of event onset times in seconds
        - 'duration': list of event durations (always 0 for LOG files)
        - 'description': list of event descriptions
    """
    fname = _ensure_path(fname)
    log_fname = fname.with_suffix(".LOG")
    if not log_fname.exists():
        warn("No LOG file exists. Annotations will not be read")
        return dict(onset=[], duration=[], description=[])
    logger.info("Found LOG file, reading events.")
    
    # Add Chinese encoding support for descriptions
    _encodings1 = ["GBK", "utf-8", "latin1"]
    _encodings = ["utf-8", "latin1"]

    with open(log_fname, "rb") as fid:  # Open in binary mode
        version = np.fromfile(fid, "|S16", 1).astype("U16")[0]
        if version not in _valid_headers:
            raise ValueError(f"Not a valid Nihon Kohden LOG file ({version})")

        fid.seek(0x91)
        n_logblocks = np.fromfile(fid, np.uint8, 1)[0]
        all_onsets = []
        all_descriptions = []
        for t_block in range(n_logblocks):
            fid.seek(0x92 + t_block * 20)
            t_blk_address = np.fromfile(fid, np.uint32, 1)[0]
            fid.seek(t_blk_address + 0x12)
            n_logs = np.fromfile(fid, np.uint8, 1)[0]
            fid.seek(t_blk_address + 0x14)
            t_logs = np.fromfile(fid, "|S45", n_logs)
            for t_log in t_logs:
                # Decode description (first 20 bytes)
                for enc in _encodings1:
                    try:
                        t_desc = t_log[:20].decode(enc).strip("\x00")
                    except UnicodeDecodeError:
                        continue
                    else:
                        break
                else:
                    warn(f"Could not decode log description as one of {_encodings1}")
                    continue
                
                # Decode timestamp (bytes 20-26)
                for enc in _encodings:
                    try:
                        t_onset = t_log.decode(enc)[20:26]
                    except UnicodeDecodeError:
                        continue
                    else:
                        break
                else:
                    warn(f"Could not decode log timestamp as one of {_encodings}")
                    continue

                try:
                    t_onset = datetime.strptime(t_onset, "%H%M%S")
                    t_onset = t_onset.hour * 3600 + t_onset.minute * 60 + t_onset.second
                except ValueError:
                    warn(f"Invalid timestamp format: {t_onset}")
                    continue
                all_onsets.append(t_onset)
                all_descriptions.append(t_desc)

        annots = dict(
            onset=all_onsets,
            duration=[0] * len(all_onsets),
            description=all_descriptions,
        )
    return annots

def _map_ch_to_type(ch_name):
    ch_type_pattern = OrderedDict(
        [("stim", ("Mark",)), ("misc", ("DC", "NA", "Z", "$")), ("bio", ("X",))]
    )
    for key, kinds in ch_type_pattern.items():
        if any(kind in ch_name for kind in kinds):
            return key
    return "eeg"

"""
def _map_ch_to_specs(ch_name):
    unit_mult = 1e-3
    phys_min = -12002.9
    phys_max = 12002.56
    dig_min = -32768
    if ch_name.upper() in _default_chan_labels:
        idx = _default_chan_labels.index(ch_name.upper())
        if (idx < 42 or idx > 73) and idx not in [76, 77]:
            unit_mult = 1e-6
            phys_min = -3200
            phys_max = 3199.902
    t_range = phys_max - phys_min
    cal = t_range / 65535
    offset = #phys_min - (dig_min * cal)

    out = dict(
        unit=unit_mult,
        phys_min=phys_min,
        phys_max=phys_max,
        dig_min=dig_min,
        cal=cal,
        offset=offset,
    )
    return out
"""
def _map_ch_to_specs(ch_name):
    unit_mult = 1e-6 * 4
    phys_min = -3200
    phys_max = 3199.902
    dig_min = -32768
    if ch_name.upper() in _default_chan_labels:
        idx = _default_chan_labels.index(ch_name.upper())
        #print(idx)
        unit_mult = 1e-3
        phys_min = -12002.9
        phys_max = 12002.56
    t_range = phys_max - phys_min
    cal = (t_range / 65535)*unit_mult
    offset = 32768 #phys_min - (dig_min * cal)
    if ch_name=="Events":
        unit_mult = 1
        phys_min = 0
        phys_max = 1
        dig_min = 0
        cal = 1
        offset = 0

    out = dict(
        unit=unit_mult,
        phys_min=phys_min,
        phys_max=phys_max,
        dig_min=dig_min,
        cal=cal,
        offset=offset,
    )
    return out

@fill_doc
class RawNihon(BaseRaw):
    """Raw object from a Nihon Kohden EEG file.

    Parameters
    ----------
    fname : path-like
        Path to the Nihon Kohden data ``.eeg`` file.
    preload : bool
        If True, all data are loaded at initialization.
    %(verbose)s

    See Also
    --------
    mne.io.Raw : Documentation of attributes and methods.
    """

    @verbose
    def __init__(self, fname, preload=False, verbose=None):
        fname = _check_fname(fname, "read", True, "fname")
        data_name = fname.name
        logger.info(f"Loading {data_name}")

        header = _read_nihon_header(fname)
        metadata = _read_nihon_metadata(fname)

        # n_chan = len(header['ch_names']) + 1
        sfreq = header["sfreq"]
        # data are multiplexed int16
        ch_names = header["ch_names"]
        ch_types = [_map_ch_to_type(x) for x in ch_names]

        info = create_info(ch_names, sfreq, ch_types)
        n_samples = header["n_samples"]

        if "meas_date" in metadata:
            with info._unlock():
                info["meas_date"] = metadata["meas_date"]

        chs = {x: _map_ch_to_specs(x) for x in info["ch_names"]}

        cal = np.array([chs[x]["cal"] for x in info["ch_names"]], float)[:, np.newaxis]
        offsets = np.array([chs[x]["offset"] for x in info["ch_names"]], float)[
            :, np.newaxis
        ]
        gains = np.array([chs[x]["unit"] for x in info["ch_names"]], float)[
            :, np.newaxis
        ]

        raw_extras = dict(cal=cal, offsets=offsets, gains=gains, header=header)
        for i_ch, ch_name in enumerate(info["ch_names"]):
            t_range = chs[ch_name]["phys_max"] - chs[ch_name]["phys_min"]
            info["chs"][i_ch]["range"] = t_range
            info["chs"][i_ch]["cal"] = 1 / t_range

        super().__init__(
            info,
            preload=preload,
            last_samps=(n_samples - 1,),
            filenames=[fname.as_posix()],
            orig_format="short",
            raw_extras=[raw_extras],
        )

        # Get annotations from LOG file
        annots = _read_nihon_annotations(fname)

        # Annotate acquisition skips
        controlblock = header["controlblocks"][0]
        cur_sample = 0
        if controlblock["n_datablocks"] > 1:
            for i_block in range(controlblock["n_datablocks"] - 1):
                t_block = controlblock["datablocks"][i_block]
                cur_sample = cur_sample + t_block["n_samples"]
                cur_tpoint = (cur_sample - 0.5) / t_block["sfreq"]
                # Add annotations as in append raw
                annots["onset"].append(cur_tpoint)
                annots["duration"].append(0.0)
                annots["description"].append("BAD boundary")
                annots["onset"].append(cur_tpoint)
                annots["duration"].append(0.0)
                annots["description"].append("EDGE boundary")

        annotations = Annotations(**annots, orig_time=info["meas_date"])
        self.set_annotations(annotations)

    def _read_segment_file(self, data, idx, fi, start, stop, cals, mult):
        """Read a chunk of raw data."""
        # For now we assume one control block
        header = self._raw_extras[fi]["header"]

        # Get the original cal, offsets and gains
        cal = self._raw_extras[fi]["cal"]
        offsets = self._raw_extras[fi]["offsets"]
        gains = self._raw_extras[fi]["gains"]
        # get the right datablock
        datablocks = header["controlblocks"][0]["datablocks"]
        ends = np.cumsum([t["n_samples"] for t in datablocks])

        start_block = np.where(start < ends)[0][0]
        stop_block = np.where(stop <= ends)[0][0]
        if start_block != stop_block:
            # Recursive call for each block independently
            new_start = start
            sample_start = 0
            for t_block_idx in range(start_block, stop_block + 1):
                t_block = datablocks[t_block_idx]
                if t_block == stop_block:
                    # If its the last block, we stop on the last sample to read
                    new_stop = stop
                else:
                    # Otherwise, stop on the last sample of the block
                    new_stop = t_block["n_samples"] + new_start
                samples_to_read = new_stop - new_start
                sample_stop = sample_start + samples_to_read

                self._read_segment_file(
                    data[:, sample_start:sample_stop],
                    idx,
                    fi,
                    new_start,
                    new_stop,
                    cals,
                    mult,
                )

                # Update variables for next loop
                sample_start = sample_stop
                new_start = new_stop
        else:
            datablock = datablocks[start_block]
            datastart = datablock['extblock3_address']+ 72 + (((datablock["n_channels"])-1) * 10)
            
            n_channels = datablock["n_channels"]   #+1
            print(n_channels)
            #datastart = datablock["extblock3_address"]
            #+ 0x27 + (datablock["n_channels"] * 10)
            # Compute start offset based on the beginning of the block
            rel_start = start
            if start_block != 0:
                rel_start = start - ends[start_block - 1]
            start_offset = datastart + rel_start * n_channels * 2
            # Compute stop offset based on the beginning of the block   

            

            with open(self.filenames[fi], "rb") as fid:
                to_read = int((stop - start)) * int((n_channels))
                fid.seek(start_offset)
                # Read unsigned 16-bit data and convert to signed int16
                block_data = np.fromfile(fid, "<u2", to_read) + 0x8000
                block_data = block_data.astype(np.int16)
                block_data = block_data.reshape(n_channels, -1, order="F")
                block_data = block_data.astype(np.float64)
                # Apply calibration
                block_data = block_data * cal
                # Handle trigger channel (last channel): add offset
                block_data[-1] = block_data[-1] + 32768
                _mult_cal_one(data, block_data, idx, cals, mult)
