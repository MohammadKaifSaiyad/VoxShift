"""initial schema (SPEC 7.2)

Revision ID: 0001
Revises:
"""

import sqlalchemy as sa
from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "jobs",
        sa.Column("id", sa.String(length=32), nullable=False),
        sa.Column("status", sa.String(length=16), nullable=False),
        sa.Column("current_stage", sa.String(length=32), nullable=True),
        sa.Column("progress", sa.Float(), nullable=False),
        sa.Column("source_type", sa.String(length=8), nullable=False),
        sa.Column("source_url", sa.Text(), nullable=True),
        sa.Column("original_filename", sa.Text(), nullable=False),
        sa.Column("source_sha256", sa.String(length=64), nullable=True),
        sa.Column("source_language", sa.String(length=16), nullable=False),
        sa.Column("target_language", sa.String(length=16), nullable=False),
        sa.Column("consent_confirmed", sa.Boolean(), nullable=False),
        sa.Column("idempotency_key", sa.String(length=128), nullable=False),
        sa.Column("config_snapshot", sa.JSON(), nullable=False),
        sa.Column("background_mode", sa.String(length=32), nullable=True),
        sa.Column("audio_stream_index", sa.Integer(), nullable=True),
        sa.Column("audio_offset_s", sa.Float(), nullable=False),
        sa.Column("pause_after_translation", sa.Boolean(), nullable=False),
        sa.Column("cast_review_mode", sa.String(length=8), nullable=False),
        sa.Column("error_type", sa.String(length=64), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("warnings", sa.JSON(), nullable=False),
        sa.Column("metadata", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("idempotency_key"),
    )
    op.create_index(op.f("ix_jobs_status"), "jobs", ["status"], unique=False)
    op.create_table(
        "metrics",
        sa.Column("id", sa.String(length=32), nullable=False),
        sa.Column("job_id", sa.String(length=32), nullable=False),
        sa.Column("stage", sa.String(length=32), nullable=True),
        sa.Column("name", sa.String(length=128), nullable=False),
        sa.Column("value", sa.Float(), nullable=False),
        sa.Column("unit", sa.String(length=32), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["job_id"], ["jobs.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(op.f("ix_metrics_job_id"), "metrics", ["job_id"], unique=False)
    op.create_table(
        "segments",
        sa.Column("id", sa.String(length=32), nullable=False),
        sa.Column("job_id", sa.String(length=32), nullable=False),
        sa.Column("idx", sa.Integer(), nullable=False),
        sa.Column("speaker_id", sa.String(length=64), nullable=True),
        sa.Column("src_start", sa.Float(), nullable=False),
        sa.Column("src_end", sa.Float(), nullable=False),
        sa.Column("src_text", sa.Text(), nullable=False),
        sa.Column("src_words", sa.JSON(), nullable=False),
        sa.Column("language", sa.String(length=16), nullable=True),
        sa.Column("language_confidence", sa.Float(), nullable=True),
        sa.Column("asr_confidence", sa.Float(), nullable=True),
        sa.Column("avg_logprob", sa.Float(), nullable=True),
        sa.Column("no_speech_prob", sa.Float(), nullable=True),
        sa.Column("is_overlap", sa.Boolean(), nullable=False),
        sa.Column("assignment_overlap", sa.Float(), nullable=True),
        sa.Column("speaker_cos", sa.Float(), nullable=True),
        sa.Column("speaker_margin", sa.Float(), nullable=True),
        sa.Column("speaker_confidence", sa.Float(), nullable=True),
        sa.Column("flags", sa.JSON(), nullable=False),
        sa.Column("available_s", sa.Float(), nullable=True),
        sa.Column("hard_limit_s", sa.Float(), nullable=True),
        sa.Column("tgt_text", sa.Text(), nullable=True),
        sa.Column("tts_text", sa.Text(), nullable=True),
        sa.Column("tgt_budget_chars", sa.Integer(), nullable=True),
        sa.Column("rewrite_count", sa.Integer(), nullable=False),
        sa.Column("dub_status", sa.String(length=16), nullable=False),
        sa.Column("skip_reason", sa.String(length=32), nullable=True),
        sa.Column("voice_id", sa.String(length=32), nullable=True),
        sa.Column("seed", sa.Integer(), nullable=True),
        sa.Column("tts_attempts", sa.Integer(), nullable=False),
        sa.Column("drift_cos", sa.Float(), nullable=True),
        sa.Column("seg_hash", sa.String(length=64), nullable=True),
        sa.Column("tts_path", sa.Text(), nullable=True),
        sa.Column("gen_dur", sa.Float(), nullable=True),
        sa.Column("final_dur", sa.Float(), nullable=True),
        sa.Column("fit_method", sa.String(length=32), nullable=True),
        sa.Column("placement_start", sa.Float(), nullable=True),
        sa.Column("ripple_delay_s", sa.Float(), nullable=True),
        sa.Column("needs_review", sa.Boolean(), nullable=False),
        sa.Column("warnings", sa.JSON(), nullable=False),
        sa.ForeignKeyConstraint(["job_id"], ["jobs.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(op.f("ix_segments_job_id"), "segments", ["job_id"], unique=False)
    op.create_table(
        "speaker_overrides",
        sa.Column("id", sa.String(length=32), nullable=False),
        sa.Column("job_id", sa.String(length=32), nullable=False),
        sa.Column("seq", sa.Integer(), nullable=False),
        sa.Column("action", sa.String(length=32), nullable=False),
        sa.Column("payload", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["job_id"], ["jobs.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(op.f("ix_speaker_overrides_job_id"), "speaker_overrides", ["job_id"], unique=False)
    op.create_table(
        "speaker_profiles",
        sa.Column("id", sa.String(length=32), nullable=False),
        sa.Column("job_id", sa.String(length=32), nullable=False),
        sa.Column("speaker_label", sa.String(length=64), nullable=False),
        sa.Column("display_name", sa.String(length=128), nullable=True),
        sa.Column("status", sa.String(length=16), nullable=False),
        sa.Column("merged_into", sa.String(length=32), nullable=True),
        sa.Column("speech_seconds", sa.Float(), nullable=False),
        sa.Column("segment_count", sa.Integer(), nullable=False),
        sa.Column("gender", sa.String(length=16), nullable=True),
        sa.Column("gender_confidence", sa.Float(), nullable=True),
        sa.Column("voice_id", sa.String(length=32), nullable=True),
        sa.Column("reference_segment_ids", sa.JSON(), nullable=False),
        sa.Column("reference_quality", sa.Float(), nullable=True),
        sa.Column("similar_to", sa.JSON(), nullable=False),
        sa.ForeignKeyConstraint(["job_id"], ["jobs.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(op.f("ix_speaker_profiles_job_id"), "speaker_profiles", ["job_id"], unique=False)
    op.create_table(
        "stage_runs",
        sa.Column("id", sa.String(length=32), nullable=False),
        sa.Column("job_id", sa.String(length=32), nullable=False),
        sa.Column("stage", sa.String(length=32), nullable=False),
        sa.Column("attempt", sa.Integer(), nullable=False),
        sa.Column("status", sa.String(length=16), nullable=False),
        sa.Column("input_hash", sa.String(length=64), nullable=True),
        sa.Column("effective_config", sa.JSON(), nullable=False),
        sa.Column("worker_id", sa.String(length=128), nullable=True),
        sa.Column("heartbeat_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("provider_pid", sa.Integer(), nullable=True),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("error_type", sa.String(length=64), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("stderr_path", sa.Text(), nullable=True),
        sa.Column("metrics", sa.JSON(), nullable=False),
        sa.ForeignKeyConstraint(["job_id"], ["jobs.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("job_id", "stage", "attempt"),
    )
    op.create_index(op.f("ix_stage_runs_job_id"), "stage_runs", ["job_id"], unique=False)
    op.create_table(
        "voices",
        sa.Column("voice_id", sa.String(length=32), nullable=False),
        sa.Column("job_id", sa.String(length=32), nullable=False),
        sa.Column("speaker_id", sa.String(length=64), nullable=True),
        sa.Column("source", sa.String(length=16), nullable=False),
        sa.Column("provider", sa.String(length=64), nullable=False),
        sa.Column("model_lock_id", sa.String(length=128), nullable=True),
        sa.Column("reference_path", sa.Text(), nullable=True),
        sa.Column("reference_sha256", sa.String(length=64), nullable=True),
        sa.Column("conditioning_path", sa.Text(), nullable=True),
        sa.Column("conditioning_sha256", sa.String(length=64), nullable=True),
        sa.Column("seed_list", sa.JSON(), nullable=False),
        sa.Column("exaggeration", sa.Float(), nullable=True),
        sa.Column("cfg_weight", sa.Float(), nullable=True),
        sa.Column("voice_cps", sa.Float(), nullable=True),
        sa.Column("audition_score", sa.Float(), nullable=True),
        sa.Column("fallback_reason", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["job_id"], ["jobs.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("voice_id"),
    )
    op.create_index(op.f("ix_voices_job_id"), "voices", ["job_id"], unique=False)
    op.create_table(
        "artifacts",
        sa.Column("id", sa.String(length=32), nullable=False),
        sa.Column("job_id", sa.String(length=32), nullable=False),
        sa.Column("stage_run_id", sa.String(length=32), nullable=True),
        sa.Column("kind", sa.String(length=32), nullable=False),
        sa.Column("name", sa.String(length=256), nullable=False),
        sa.Column("path", sa.Text(), nullable=False),
        sa.Column("sha256", sa.String(length=64), nullable=False),
        sa.Column("size", sa.Integer(), nullable=False),
        sa.Column("downloadable", sa.Boolean(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["job_id"], ["jobs.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["stage_run_id"], ["stage_runs.id"], ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("job_id", "name"),
    )
    op.create_index(op.f("ix_artifacts_job_id"), "artifacts", ["job_id"], unique=False)
    op.create_table(
        "remote_batches",
        sa.Column("batch_id", sa.String(length=32), nullable=False),
        sa.Column("job_id", sa.String(length=32), nullable=False),
        sa.Column("stage_run_id", sa.String(length=32), nullable=True),
        sa.Column("schema_version", sa.Integer(), nullable=False),
        sa.Column("snapshot_hash", sa.String(length=64), nullable=False),
        sa.Column("input_manifest_sha256", sa.String(length=64), nullable=False),
        sa.Column("result_manifest_sha256", sa.String(length=64), nullable=True),
        sa.Column("execution_host", sa.String(length=64), nullable=False),
        sa.Column("remote_run_id", sa.String(length=128), nullable=True),
        sa.Column("remote_run_version", sa.String(length=64), nullable=True),
        sa.Column("status", sa.String(length=16), nullable=False),
        sa.Column("submitted_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("remote_started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("remote_finished_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("imported_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("timeout_s", sa.Float(), nullable=True),
        sa.Column("transfer_metrics", sa.JSON(), nullable=False),
        sa.Column("setup_metrics", sa.JSON(), nullable=False),
        sa.Column("queue_metrics", sa.JSON(), nullable=False),
        sa.Column("cancellation_state", sa.String(length=32), nullable=True),
        sa.ForeignKeyConstraint(["job_id"], ["jobs.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["stage_run_id"], ["stage_runs.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("batch_id"),
    )
    op.create_index(op.f("ix_remote_batches_job_id"), "remote_batches", ["job_id"], unique=False)
    op.create_table(
        "segment_overrides",
        sa.Column("id", sa.String(length=32), nullable=False),
        sa.Column("job_id", sa.String(length=32), nullable=False),
        sa.Column("segment_id", sa.String(length=32), nullable=False),
        sa.Column("seq", sa.Integer(), nullable=False),
        sa.Column("field", sa.String(length=32), nullable=False),
        sa.Column("value", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["job_id"], ["jobs.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["segment_id"], ["segments.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(op.f("ix_segment_overrides_job_id"), "segment_overrides", ["job_id"], unique=False)
    op.create_index(
        op.f("ix_segment_overrides_segment_id"), "segment_overrides", ["segment_id"], unique=False
    )
    op.create_table(
        "remote_copies",
        sa.Column("id", sa.String(length=32), nullable=False),
        sa.Column("batch_id", sa.String(length=32), nullable=False),
        sa.Column("platform", sa.String(length=32), nullable=False),
        sa.Column("remote_object_id", sa.String(length=256), nullable=False),
        sa.Column("remote_object_version", sa.String(length=64), nullable=True),
        sa.Column("kind", sa.String(length=32), nullable=False),
        sa.Column("cleanup_status", sa.String(length=32), nullable=False),
        sa.Column("cleanup_requested_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("deletion_confirmed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("retention_note", sa.Text(), nullable=True),
        sa.ForeignKeyConstraint(["batch_id"], ["remote_batches.batch_id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(op.f("ix_remote_copies_batch_id"), "remote_copies", ["batch_id"], unique=False)


def downgrade() -> None:
    op.drop_table("remote_copies")
    op.drop_table("segment_overrides")
    op.drop_table("remote_batches")
    op.drop_table("artifacts")
    op.drop_table("voices")
    op.drop_table("stage_runs")
    op.drop_table("speaker_profiles")
    op.drop_table("speaker_overrides")
    op.drop_table("segments")
    op.drop_table("metrics")
    op.drop_table("jobs")
