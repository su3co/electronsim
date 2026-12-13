import os
from pathlib import Path

import pytest
from electronsim import liberty


def test_round_trip_preserves_repeated_arcs_strings_templates_and_unknown_groups(tmp_path):
    original = '''/* License */
library (small) {
  time_unit : "1ns";
  lu_table_template (delays) { variable_1 : input_net_transition; index_1 ("0.01, 0.2"); }
  cell ("gate") {
    pin (Y) {
      function : "!(A*B)";
      timing () { related_pin : "A"; when : "B";
        cell_fall (delays) { values ("0.12000000001, 0.16"); }
      }
      timing () { related_pin : "B"; when : "A"; }
    }
    custom (x, y) { info : "a; /*literal*/"; }
  }
}
'''
    lib = liberty.loads(original)
    pin = lib.group("cell", "gate").group("pin", "Y")
    assert pin.attr("function") == "!(A*B)"
    assert [arc.attr("when") for arc in pin.groups("timing")] == ["B", "A"]
    table = pin.groups("timing")[0].group("cell_fall", "delays")
    assert table.rows() == [[.12000000001, .16]]
    output = tmp_path/"copy.lib"
    liberty.write(lib, output)
    assert output.read_text().startswith("/* License */")
    assert liberty.read(output) == lib
    table.set_rows([[.25, .5]])
    assert table.rows() == [[.25, .5]]
    for bad in ('library(x){ a: ; }', 'library(x){', 'library(x){} junk'):
        with pytest.raises(ValueError, match="line"):
            liberty.loads(bad)


def test_complete_kit_library_survives_a_round_trip():
    root = os.environ.get("IHP_PDK")
    if not root:
        pytest.skip("set IHP_PDK for the reference library")
    path = Path(root)/"libs.ref/sg13g2_stdcell/lib/sg13g2_stdcell_typ_1p20V_25C.lib"
    if not path.is_file():
        pytest.skip("typical timing library absent")
    library = liberty.read(path)
    assert len(library.groups("cell")) == 84
    assert liberty.loads(liberty.dumps(library)) == library
