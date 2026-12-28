"""1.1.5: a product with its PDS4 label (.xml) beside it is read from its own attached label.

``rpp pds fetch`` and ``rpp example fetch`` download each ``.IMG`` with its ``.xml``; the reader then took the PDS4
label, which RPP cannot use, and nothing could be read.  An archive of ``.IMG`` files alone hid this."""
import numpy as np
import pytest

pdr = pytest.importorskip("pdr")

RECORD = 512


def write_product(folder, stem="NLF_TEST", lines=4, samples=RECORD // 2):
    """A small product in the form of a Mars 2020 ``.IMG``: an attached ODL label, then 16-bit pixels."""
    text = "\r\n".join([
        "ODL_VERSION_ID = ODL3", "RECORD_TYPE = FIXED_LENGTH", f"RECORD_BYTES = {RECORD}",
        f"FILE_RECORDS = {1 + lines}", "LABEL_RECORDS = 1", "^IMAGE = 2", "INSTRUMENT_ID = NAVCAM_LEFT",
        "OBJECT = IMAGE", f"  LINES = {lines}", f"  LINE_SAMPLES = {samples}", "  BANDS = 1",
        "  SAMPLE_TYPE = MSB_INTEGER", "  SAMPLE_BITS = 16", "END_OBJECT = IMAGE", "END", ""])
    assert len(text) <= RECORD
    pixels = np.arange(lines * samples, dtype=">i2").reshape(lines, samples)
    f = folder / f"{stem}.IMG"
    f.write_bytes(text.encode("ascii").ljust(RECORD) + pixels.tobytes())
    return f, pixels


PDS4 = """<?xml version="1.0" encoding="UTF-8"?>
<Product_Observational xmlns="http://pds.nasa.gov/pds4/pds/v1">
  <Identification_Area>
    <logical_identifier>urn:nasa:pds:test:data:nlf_test</logical_identifier><version_id>1.0</version_id>
    <title>test</title><information_model_version>1.14.0.0</information_model_version>
    <product_class>Product_Observational</product_class>
  </Identification_Area>
  <File_Area_Observational>
    <File><file_name>{name}</file_name></File>
    <Array_2D_Image>
      <name>image data</name><local_identifier>IMAGE_DATA</local_identifier>
      <offset unit="byte">{offset}</offset><axes>2</axes><axis_index_order>Last Index Fastest</axis_index_order>
      <Element_Array><data_type>SignedMSB2</data_type></Element_Array>
      <Axis_Array><axis_name>Line</axis_name><elements>{lines}</elements><sequence_number>1</sequence_number></Axis_Array>
      <Axis_Array><axis_name>Sample</axis_name><elements>{samples}</elements><sequence_number>2</sequence_number></Axis_Array>
    </Array_2D_Image>
  </File_Area_Observational>
</Product_Observational>
"""


@pytest.mark.parametrize("xml", [False, True])
def test_a_product_reads_the_same_with_and_without_its_pds4_label_beside_it(tmp_path, xml):
    from rover_photogrammetry.labels import has_attached_label, label_get, read_pds
    f, pixels = write_product(tmp_path)
    if xml:
        f.with_suffix(".xml").write_text(PDS4.format(name=f.name, offset=RECORD, lines=pixels.shape[0],
                                                     samples=pixels.shape[1]), encoding="utf-8")
        assert pdr.read(str(f)).standard == "PDS4"            # what the reader does when left to choose
    assert has_attached_label(f)
    label, image = read_pds(f)
    assert label_get(label, "INSTRUMENT_ID") == "NAVCAM_LEFT"
    assert np.array_equal(image, pixels)
    assert read_pds(f, load_image=False)[1] is None


def test_a_file_without_an_attached_label_is_left_to_the_reader(tmp_path):
    from rover_photogrammetry.labels import has_attached_label
    f = tmp_path / "x.IMG"
    f.write_bytes(bytes(64))
    assert not has_attached_label(f)
