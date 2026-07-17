"""CSV document loader — converts tabular data to readable text."""

from __future__ import annotations

from .base import BaseLoader, LoadedDocument
from ..utils import get_logger, clean_text

logger = get_logger(__name__)


class CSVLoader(BaseLoader):
    """
    Load CSV files and convert them to a human-readable text format.

    Each row is rendered as ``field: value`` lines so that an LLM can
    understand the tabular data without needing the raw CSV structure.

    Requires: ``pandas``  (``pip install pandas``)
    """

    def __init__(self, file_path: str, *, delimiter: str = ",") -> None:
        super().__init__(file_path)
        self.delimiter = delimiter

    def load(self) -> LoadedDocument:
        try:
            import pandas as pd  # noqa: PLC0415
        except ImportError as exc:
            raise ImportError(
                "pandas is required to load CSV files. "
                "Install it with: pip install pandas"
            ) from exc

        logger.info("📄 Loading CSV: %s", self.file_path.name)

        df = pd.read_csv(str(self.file_path), delimiter=self.delimiter)
        rows_text: list[str] = []

        for idx, row in df.iterrows():
            row_lines = [f"Row {idx + 1}:"]
            for col, val in row.items():
                if pd.notna(val):
                    row_lines.append(f"  {col}: {val}")
            rows_text.append("\n".join(row_lines))

        full_text = clean_text("\n\n".join(rows_text))

        logger.info(
            "✅ CSV loaded: %d rows × %d columns, %d characters.",
            len(df),
            len(df.columns),
            len(full_text),
        )

        return LoadedDocument(
            text=full_text,
            source=str(self.file_path),
            document_name=self._document_name(),
            file_type=self._file_type(),
            file_size_bytes=self._file_size(),
            total_pages=None,
            extra={"rows": len(df), "columns": list(df.columns)},
        )
