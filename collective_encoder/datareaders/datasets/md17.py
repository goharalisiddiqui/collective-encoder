import os
from typing import List, Optional

from collective_encoder.datareaders.external_dataset import ExternalDatasetReaderBase


class MD17Reader(ExternalDatasetReaderBase):
    """
    Data reader for the revised MD17 (rMD17) and original MD17 datasets.

    When ``revised=True`` (default), downloads and reads trajectories from the
    revised MD17 archive hosted on Materials Cloud (record ``pfffs-fff86``;
    recalculated energies/forces, shuffled 100k subsampled frames).

    When ``revised=False``, downloads and reads the original chronological,
    contiguous MD17 ``.npz`` trajectories hosted on ``quantum-machine.org``
    (uniform 0.5 fs time step), suitable for time-series forecasting tasks.

    Supported molecules include aspirin, azobenzene, benzene, ethanol,
    malonaldehyde, naphthalene, paracetamol, salicylic_acid (or salicylic),
    toluene, and uracil.

    Data arrays available in ``self.raw_data``:
    - Revised MD17 (``revised=True``): ``coords``, ``nuclear_charges``,
      ``energies``, ``forces``, ``old_indices``, ``old_energies``,
      ``old_forces``.
    - Original MD17 (``revised=False``): ``R`` (coordinates in Å), ``z``
      (atomic numbers), ``E`` (energies in kcal/mol), ``F`` (forces in
      kcal/mol/Å).

    Parameters
    ----------
    args : dict, optional
        Dictionary of configuration options. Valid keys include:
        - ``molecule_name`` (str or list of str): The name (or list of names)
          of the MD17 molecule(s).
        - ``revised`` (bool, default ``True``): If ``True``, load revised MD17
          (rMD17). If ``False``, load original chronological MD17 trajectories.
        - ``data_dir`` (str, optional): The directory where data should be
          downloaded/cached.
        - ``parallel`` (bool, optional): Whether to use multiprocessing.
    kwargs : dict
        Additional arguments forwarded to :class:`ExternalDatasetReaderBase`.
    """
    _IDENTIFIER = "MD17"

    _REQUIRED_ARGS = ExternalDatasetReaderBase._REQUIRED_ARGS + [
        'molecule_name'
    ]

    _OPTIONAL_ARGS = ExternalDatasetReaderBase._OPTIONAL_ARGS.copy()
    _OPTIONAL_ARGS.update({
        "revised": True,
    })

    _ARCHIVE_URL = "https://archive.materialscloud.org/records/pfffs-fff86/files/rmd17.tar.bz2"
    _ORIGINAL_BASE_URL = "http://www.quantum-machine.org/gdml/data/npz"

    _MOLECULES = {
        "aspirin": "aspirin",
        "azobenzene": "azobenzene",
        "benzene": "benzene",
        "ethanol": "ethanol",
        "malonaldehyde": "malonaldehyde",
        "naphthalene": "naphthalene",
        "paracetamol": "paracetamol",
        "salicylic": "salicylic",
        "salicylic_acid": "salicylic",
        "toluene": "toluene",
        "uracil": "uracil",
    }

    _ORIGINAL_FILENAMES = {
        "aspirin": "md17_aspirin.npz",
        "azobenzene": "azobenzene_dft.npz",
        "benzene": "md17_benzene2017.npz",
        "ethanol": "md17_ethanol.npz",
        "malonaldehyde": "md17_malonaldehyde.npz",
        "naphthalene": "md17_naphthalene.npz",
        "paracetamol": "paracetamol_dft.npz",
        "salicylic": "md17_salicylic.npz",
        "toluene": "md17_toluene.npz",
        "uracil": "md17_uracil.npz",
    }

    def _validate_molecule(self):
        """
        Check if the requested molecule(s) exist in the MD17 dataset.
        Supports either a single molecule name string or a list of molecule names.
        """
        if isinstance(self.molecule_name, str):
            raw_molecules = [self.molecule_name]
        elif isinstance(self.molecule_name, (list, tuple)) and len(self.molecule_name) > 0:
            raw_molecules = list(self.molecule_name)
        else:
            self.raise_error(
                "'molecule_name' must be a non-empty string or list of strings."
            )

        validated_names: List[str] = []
        file_keys: List[str] = []
        for mol in raw_molecules:
            if not isinstance(mol, str):
                self.raise_error(
                    f"Each molecule name must be a string, got {type(mol).__name__}."
                )
            molecule = mol.lower()
            if molecule not in self._MOLECULES:
                self.raise_error(
                    f"Invalid molecule '{mol}' for MD17. "
                    f"Available molecules: {sorted(list(self._MOLECULES.keys()))}"
                )
            validated_names.append(molecule)
            file_keys.append(self._MOLECULES[molecule])

        self.molecule_names = validated_names
        self._molecule_file_keys = file_keys
        self.molecule_name = (
            validated_names[0] if len(validated_names) == 1 else validated_names
        )
        self._molecule_file_key = file_keys[0]

    def _get_download_url(self, molecule_key: Optional[str] = None) -> str:
        """
        Return the download URL for the configured MD17 dataset.

        Parameters
        ----------
        molecule_key : str, optional
            Canonical molecule key used when ``revised=False`` to select the
            per-molecule original MD17 ``.npz`` URL. Defaults to the first
            configured molecule.

        Returns
        -------
        str
            Download URL for the revised archive or original ``.npz`` file.
        """
        if self.revised:
            return self._ARCHIVE_URL
        key = molecule_key if molecule_key is not None else self._molecule_file_key
        filename = self._ORIGINAL_FILENAMES[key]
        return f"{self._ORIGINAL_BASE_URL}/{filename}"

    def _get_download_urls(self) -> List[str]:
        """
        Return per-molecule download URLs for all configured molecules.
        """
        if self.revised:
            return [self._ARCHIVE_URL] * len(self._molecule_file_keys)
        return [self._get_download_url(k) for k in self._molecule_file_keys]

    def _get_target_filepath(self, molecule_key: Optional[str] = None) -> str:
        """
        Locate the ``.npz`` file for the configured molecule.

        Checks candidate locations within ``data_dir`` corresponding to either
        revised MD17 (``revised=True``) or original MD17 (``revised=False``).

        Parameters
        ----------
        molecule_key : str, optional
            Canonical molecule key. Defaults to the first configured molecule.

        Returns
        -------
        str
            Resolved or default target path to the molecule's ``.npz`` file.
        """
        key = molecule_key if molecule_key is not None else self._molecule_file_key
        if getattr(self, "revised", True):
            filename = f"rmd17_{key}.npz"
            candidates = [
                os.path.join(self.data_dir, "rmd17", "npz_data", filename),
                os.path.join(self.data_dir, "npz_data", filename),
                os.path.join(self.data_dir, filename),
            ]
            default_path = os.path.join(self.data_dir, "rmd17", "npz_data", filename)
        else:
            filename = self._ORIGINAL_FILENAMES[key]
            candidates = [
                os.path.join(self.data_dir, "md17", filename),
                os.path.join(self.data_dir, filename),
            ]
            default_path = os.path.join(self.data_dir, "md17", filename)

        for path in candidates:
            if os.path.exists(path):
                return path
        return default_path

    def _get_target_filepaths(self) -> List[str]:
        """
        Locate the .npz files for all configured molecules.
        """
        return [self._get_target_filepath(k) for k in self._molecule_file_keys]
