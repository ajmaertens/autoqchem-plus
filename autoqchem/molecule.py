import logging

try:
    from openbabel import pybel  # openbabel 3.0.0

    GetSymbol = pybel.ob.GetSymbol
    GetVdwRad = pybel.ob.GetVdwRad
except ImportError:
    import pybel  # openbabel 2.4

    table = pybel.ob.OBElementTable()
    GetSymbol = table.GetSymbol
    GetVdwRad = table.GetVdwRad

from rdkit.Chem import Descriptors

from autoqchem.openbabel_utils import *
from autoqchem.rdkit_utils import *

logger = logging.getLogger(__name__)


class molecule(object):
    """Wrapper class for molecule"""

    def __init__(self, smiles=None, xyz_path=None, num_conf=5, engine='rdkit', rdkit_ff='MMFF94', ob_gen3D_option='best', large_mol=False) -> None:
        """Initialize the molecule with a conformational ensemble

        Provide either a SMILES string or an XYZ file path. If an XYZ file is
        provided, it will be converted to a canonical SMILES using OpenBabel
        before proceeding with the RDKit conformer workflow.

        :arg smiles: SMILES string (optional if xyz_path provided)
        :type smiles: str
        :arg xyz_path: path to an .xyz coordinates file (optional if smiles provided)
        :type xyz_path: str
        :arg num_conf: maximum number of conformations to generate
        :type num_conf: int
        :param engine: conformation search engine (rdkit or openbabel)
        :type engine: str
        :param rdkit_ff: rdkit supported force-field to use when engine='rdkit'
        :type rdkit_ff: str
        :param ob_gen3D_option: option to use with openbabel gen3D for search of initial geometry
        :type ob_gen3D_option: str
        :param large_mol: large molecule or not (esp with long alkyl chains). Helps with conformer generation, which often fails with rdkit default setting
        :type large_mol: bool
        """

        # Validate inputs
        if (smiles is None) and (xyz_path is None):
            raise ValueError("Provide either a SMILES string or an xyz_path.")
        if (smiles is not None) and (xyz_path is not None):
            raise ValueError("Provide only one of 'smiles' or 'xyz_path', not both.")

        # If xyz_path is provided, convert to canonical SMILES with OpenBabel
        if xyz_path is not None:
            try:
                # read first molecule from xyz and convert to canonical SMILES
                xyz_mol = next(pybel.readfile('xyz', xyz_path))
            except StopIteration:
                raise ValueError(f"Could not read any molecule from xyz file: {xyz_path}")
            # pybel write('can') may include title/comment, keep only first token
            smiles_from_xyz = xyz_mol.write('can').strip().split()[0]
            smiles = smiles_from_xyz

        # run conformer generation
        if engine == 'rdkit':
            self.elements, \
            self.conformer_coordinates, \
            self.connectivity_matrix, \
            self.charges = generate_conformations_from_rdkit(smiles=smiles, num_conf=num_conf, rdkit_ff=rdkit_ff, large_mol=large_mol)

        elif engine == 'openbabel':
            self.elements, \
            self.conformer_coordinates, \
            self.connectivity_matrix, \
            self.charges = generate_conformations_from_openbabel(smiles=smiles, num_conf=num_conf,
                                                                 ob_gen3D_option=ob_gen3D_option)

        # make an internal rdkit mol from the conformational ensemble
        self.mol = get_rdkit_mol(self.elements, self.conformer_coordinates,
                                 self.connectivity_matrix, self.charges)

        # fetch identification variables
        self.can = smiles
        self.inchi = Chem.MolToInchi(self.mol)
        self.inchikey = Chem.MolToInchiKey(self.mol)

        # add configuration info
        self.max_num_conformers = num_conf
        self.conformer_engine = engine

        # add charge and spin
        self.charge = sum(self.charges)
        self.spin = Descriptors.NumRadicalElectrons(self.mol) + 1
