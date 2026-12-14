"""Custom exception hierarchy for the AI Resume Screening platform."""


class ResumeScreeningError(Exception):
    """Base exception for all application-specific errors."""


class DataValidationError(ResumeScreeningError):
    """Raised when input data fails validation checks."""


class DataProcessingError(ResumeScreeningError):
    """Raised when the preprocessing pipeline fails."""


class ModelNotFoundError(ResumeScreeningError):
    """Raised when a required model artifact cannot be located on disk."""


class ModelTrainingError(ResumeScreeningError):
    """Raised when model training fails."""


class FileExtractionError(ResumeScreeningError):
    """Raised when text cannot be extracted from an uploaded document."""


class EmptyDocumentError(FileExtractionError):
    """Raised when an uploaded document is empty (0 bytes) or contains no extractable text."""


class CorruptedDocumentError(FileExtractionError):
    """Raised when a document is corrupted, incomplete, or fails decoding/unzipping."""


class EncryptedDocumentError(FileExtractionError):
    """Raised when a document is encrypted or password-protected and cannot be read."""


class ScannedDocumentWithoutOCRError(FileExtractionError):
    """Raised when a PDF consists of scanned images without a selectable text layer and OCR is unavailable."""


class UnsupportedFileTypeError(ResumeScreeningError):
    """Raised when an uploaded file has an unsupported extension."""


class FileTooLargeError(ResumeScreeningError):
    """Raised when an uploaded file exceeds the configured size limit."""
