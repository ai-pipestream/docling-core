"""Table cell offsets on the protobuf wire (upstream #887, fork sync 2026-11-30).

Upstream constrains every TableCell offset to ge=0 and rejects an end offset
smaller than its start. The proto keeps int32 (a switch to uint32 would change
the wire type), so a negative or inverted value can still arrive on the wire.
These tests prove such a message survives protobuf encode/decode unchanged and
is rejected when it is converted back to a DoclingDocument.
"""

from __future__ import annotations

import pytest
from google.protobuf.descriptor import FieldDescriptor
from pydantic import ValidationError

from docling_core.proto import docling_document_to_proto, proto_to_docling_document
from docling_core.proto.gen.ai.docling.core.v1 import docling_document_pb2 as pb2
from docling_core.types.doc import DocItemLabel, DoclingDocument, TableCell, TableData
from docling_core.types.doc.document import RichTableCell

OFFSET_FIELDS = (
    "start_row_offset_idx",
    "end_row_offset_idx",
    "start_col_offset_idx",
    "end_col_offset_idx",
)
INT32_MAX = 2**31 - 1


def _doc_proto(rich: bool = False) -> pb2.DoclingDocument:
    doc = DoclingDocument(name="offsets")
    table = doc.add_table(data=TableData(table_cells=[], num_rows=1, num_cols=1))
    if rich:
        target = doc.add_text(label=DocItemLabel.TEXT, text="body", parent=table)
        cell: TableCell = RichTableCell(
            text="",
            start_row_offset_idx=0,
            end_row_offset_idx=1,
            start_col_offset_idx=0,
            end_col_offset_idx=1,
            ref=target.get_ref(),
        )
    else:
        cell = TableCell(
            text="a",
            start_row_offset_idx=0,
            end_row_offset_idx=1,
            start_col_offset_idx=0,
            end_col_offset_idx=1,
        )
    table.data.table_cells = [cell]
    return docling_document_to_proto(doc)


def _wire(msg: pb2.DoclingDocument) -> pb2.DoclingDocument:
    return pb2.DoclingDocument.FromString(msg.SerializeToString())


def test_table_cell_offsets_stay_int32_on_the_wire() -> None:
    fields = pb2.TableCell.DESCRIPTOR.fields_by_name
    for name in OFFSET_FIELDS:
        assert fields[name].type == FieldDescriptor.TYPE_INT32, name


@pytest.mark.parametrize("rich", [False, True], ids=["plain", "rich"])
@pytest.mark.parametrize("field", OFFSET_FIELDS)
def test_negative_offset_survives_wire_and_is_rejected(field: str, rich: bool) -> None:
    msg = _doc_proto(rich=rich)
    setattr(msg.tables[0].data.table_cells[0], field, -1)

    decoded = _wire(msg)
    assert getattr(decoded.tables[0].data.table_cells[0], field) == -1
    assert decoded.tables[0].data.table_cells[0].HasField("ref") is rich

    with pytest.raises(ValidationError, match=field):
        proto_to_docling_document(decoded)


@pytest.mark.parametrize("rich", [False, True], ids=["plain", "rich"])
@pytest.mark.parametrize("axis", ["row", "col"])
def test_inverted_offset_range_survives_wire_and_is_rejected(axis: str, rich: bool) -> None:
    msg = _doc_proto(rich=rich)
    cell = msg.tables[0].data.table_cells[0]
    setattr(cell, f"start_{axis}_offset_idx", 2)
    setattr(cell, f"end_{axis}_offset_idx", 1)

    decoded = _wire(msg)
    assert getattr(decoded.tables[0].data.table_cells[0], f"start_{axis}_offset_idx") == 2
    assert getattr(decoded.tables[0].data.table_cells[0], f"end_{axis}_offset_idx") == 1

    with pytest.raises(ValidationError, match=f"end_{axis}_offset_idx"):
        proto_to_docling_document(decoded)


@pytest.mark.parametrize("axis", ["row", "col"])
def test_equal_start_and_end_offsets_round_trip(axis: str) -> None:
    msg = _doc_proto()
    cell = msg.tables[0].data.table_cells[0]
    setattr(cell, f"start_{axis}_offset_idx", 1)
    setattr(cell, f"end_{axis}_offset_idx", 1)

    doc = proto_to_docling_document(_wire(msg))
    out = doc.tables[0].data.table_cells[0]
    assert getattr(out, f"start_{axis}_offset_idx") == 1
    assert getattr(out, f"end_{axis}_offset_idx") == 1
    assert docling_document_to_proto(doc).tables[0].data.table_cells[0] == cell


def test_int32_max_offset_round_trips() -> None:
    msg = _doc_proto()
    cell = msg.tables[0].data.table_cells[0]
    cell.end_row_offset_idx = INT32_MAX
    cell.end_col_offset_idx = INT32_MAX

    doc = proto_to_docling_document(_wire(msg))
    out = doc.tables[0].data.table_cells[0]
    assert out.end_row_offset_idx == INT32_MAX
    assert out.end_col_offset_idx == INT32_MAX


def test_int32_overflow_is_rejected_by_protobuf() -> None:
    cell = pb2.TableCell()
    with pytest.raises(ValueError):
        cell.end_row_offset_idx = INT32_MAX + 1
