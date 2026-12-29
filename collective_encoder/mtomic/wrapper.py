from typing import Dict, List, Optional

import torch
from metatensor.torch import Labels, TensorBlock, TensorMap
from metatomic.torch import ModelOutput, System


class MetatomicCV(torch.nn.Module):
    """
    Wrapper class to export Collective Encoder models to the Metatomic ecosystem.

    This module encapsulates both a data processor (e.g., a Dataset that implements
    `get_metatomic_dataprocessor()`) and the trained PyTorch Lightning model.
    It intercepts Metatomic `System` objects, processes them into the tensor
    format the model expects, runs the model, and formats the output back into
    Metatensor formats.

    Parameters
    ----------
    dataprocessor : torch.nn.Module
        The data preprocessing module compatible with Metatomic systems.
    model : torch.nn.Module
        The trained collective variable model (e.g., the encoder).
    """
    def __init__(
        self,
        dataprocessor: torch.nn.Module,
        model: torch.nn.Module,
        num_outputs: Optional[int] = None,
    ):
        """
        Initialize the Metatomic collective variable wrapper.

        Switches ``model`` to evaluation mode and enables its ``metaD`` flag
        when present so inference returns collective variables directly.

        Parameters
        ----------
        dataprocessor : torch.nn.Module
            Data preprocessing module that converts Metatomic ``System``
            objects into the tensor representation expected by ``model``.
        model : torch.nn.Module
            Trained collective variable model (e.g., encoder) to evaluate.
        num_outputs : int, optional
            Explicit number of CV outputs for 0-atom PLUMED probes. When
            omitted, inferred from ``model.latent_dim`` or
            ``model.num_outputs`` (falling back to ``2``).
        """
        super().__init__()
        self.dataprocessor = dataprocessor
        self.model = model.eval()
        if hasattr(model, 'metaD'):
            self.model.metaD = True
        inferred_outputs = num_outputs
        if inferred_outputs is None:
            inferred_outputs = getattr(model, 'latent_dim', None)
        if inferred_outputs is None:
            inferred_outputs = getattr(model, 'num_outputs', None)
        self.num_outputs = int(inferred_outputs) if inferred_outputs is not None else 2

        # self._nl_options = NeighborListOptions(
        #     cutoff=5.0, full_list=True, strict=True
        # )

    # def requested_neighbor_lists(self) -> List[NeighborListOptions]:
    #     # request a neighbor list to be computed and stored in the system passed to
    #     # `forward`.
    #     return [self._nl_options]


    def forward(
        self,
        systems: List[System],
        outputs: Dict[str, ModelOutput],
        selected_atoms: Optional[Labels] = None,
    ) -> Dict[str, TensorMap]:
        """
        Forward pass converting Metatomic systems to model CV predictions.

        Parameters
        ----------
        systems : list of metatomic.torch.System
            List of structures to evaluate.
        outputs : dict of str to metatomic.torch.ModelOutput
            Requested outputs (should only contain 'features' mapping to 'cv').
        selected_atoms : metatensor.torch.Labels, optional
            Specific atoms to evaluate (mostly unused currently).

        Returns
        -------
        dict of str to metatensor.torch.TensorMap
            Dictionary containing the computed collective variables formatted
            as a TensorMap.

        Raises
        ------
        ValueError
            If outputs requests keys other than 'features'.
        NotImplementedError
            If per-atom CVs are requested.
        """
        if list(outputs.keys()) != ["features"]:
            raise ValueError(
                "this model can only compute 'cv', but `outputs` contains other "
                f"keys: {', '.join(outputs.keys())}"
            )

        # we don't want to worry about selected_atoms yet
        # if selected_atoms is not None:
        #     raise NotImplementedError("selected_atoms is not implemented")

        if outputs["features"].per_atom:
            raise NotImplementedError("per atom cv is not implemented")

        if len(systems) == 0 or len(systems[0].positions) == 0:
            # PLUMED will first call the model with 0 atoms to get the size of the
            # output, so we need to handle this case first
            dev = systems[0].positions.device if len(systems) > 0 else torch.device("cpu")
            dtype = systems[0].positions.dtype if len(systems) > 0 else torch.float64
            block = TensorBlock(
                torch.ones((0, self.num_outputs), dtype=dtype, device=dev) * 42.0,
                samples=Labels("system", torch.zeros((0, 1), dtype=torch.int32, device=dev)),
                components=[],
                properties=Labels("cv", torch.arange(self.num_outputs, dtype=torch.int32, device=dev).reshape(self.num_outputs, 1)),
            )
            return {"features": TensorMap(keys=Labels("_", torch.tensor([[0]], dtype=torch.int32, device=dev)), blocks=[block])}

        model_input = self.dataprocessor(systems, outputs, selected_atoms)
        if len(model_input.shape) == 1:
            model_input = model_input.view(1, -1) # ensure batch dimension
        cv = self.model(model_input)
        n_cv = int(cv.shape[-1])
        dev = cv.device

        block = TensorBlock(
            values=cv,
            samples=Labels("system", torch.arange(len(systems), dtype=torch.int32, device=dev).reshape(-1, 1)),
            components=[],
            properties=Labels("cv", torch.arange(n_cv, dtype=torch.int32, device=dev).reshape(n_cv, 1)),
        )
        return {
            "features": TensorMap(keys=Labels("_", torch.tensor([[0]], dtype=torch.int32, device=dev)), blocks=[block])
        }
