"""Point-Set Local Transformer with source encoding and query decoding."""
from ._core import _CompactExecutionCore, _SourceQueryCore


class PLT(_CompactExecutionCore):
    """PLT with local attention, global communication, and independent queries.

    One source block aggregates fine points into centers. The remaining
    encoder blocks and query decoder use those centers. Standard and
    memory-optimized execution share the same learned parameters.
    """

    def __init__(
        self, *, source_layers=4, source_processing="center_compress",
        decoder_source_mode="centers", attention_backend="csr",
        source_execution="active_compact", **options,
    ):
        if source_processing != "center_compress":
            raise ValueError("PLT supports only source_processing='center_compress'")
        if decoder_source_mode != "centers":
            raise ValueError("PLT decodes only from retained centers")
        if source_layers < 1:
            raise ValueError("PLT requires at least one source encoder block")
        if source_execution not in {"full", "active_compact"}:
            raise ValueError("source_execution must be 'full' or 'active_compact'")
        if source_execution == "full" and any((
            options.get("checkpoint_source_blocks", False),
            options.get("checkpoint_decoder", False),
            options.get("decoder_chunk_size") is not None,
            options.get("compact_decoder_sources", False),
            options.get("decoder_order", "input") != "input",
            options.get("decoder_execution", "chunk_major") != "chunk_major",
        )):
            raise ValueError("Memory-optimized execution options require source_execution='active_compact'")
        super().__init__(
            source_layers=source_layers, source_processing="center_compress",
            decoder_source_mode="centers", attention_backend=attention_backend,
            **options,
        )
        self.source_execution = source_execution

    def forward(self, *args, **kwargs):
        if self.source_execution == "full":
            return _SourceQueryCore.forward(self, *args, **kwargs)
        return super().forward(*args, **kwargs)

    def _run_source_block(self, block, hidden, geometry, **kwargs):
        if self.source_execution == "full":
            return _SourceQueryCore._run_source_block(self, block, hidden, geometry, **kwargs)
        return super()._run_source_block(block, hidden, geometry, **kwargs)

    def _decode_queries(self, *args, **kwargs):
        if self.source_execution == "full":
            return _SourceQueryCore._decode_queries(self, *args, **kwargs)
        return super()._decode_queries(*args, **kwargs)


__all__ = ["PLT"]
