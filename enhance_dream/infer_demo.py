# enhance_dream/infer_demo.py
"""
Single-file restore sketch (not a library).

Real implementation: ``enhance_dream.inference``
Batch entrypoint: ``scripts/infer_batch.py``

Example once ``codec`` / ``model`` are loaded like ``train.py``:

    from enhance_dream.inference import enhance_one_file

    enhance_one_file(
        degraded_path="noisy.flac",
        output_path="restored.wav",
        codec=codec,
        model=model,
        source_sample_rate=24000,
        chunk_seconds=3.0,
        overlap_seconds=1.0,
        chunk_batch_size=4,
        steps=32,
        temperature=0.0,
    )
"""
