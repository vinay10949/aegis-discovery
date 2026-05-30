"""Add pipeline_runs table for observability trace linking.

Revision ID: 002_pipeline_runs
Revises: 001_initial
Create Date: 2026-05-26 12:00:00.000000

Stores metadata about each pipeline invocation including
Langfuse trace IDs and LangSmith run IDs for cross-referencing
between the application database and observability platforms.
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB

# revision identifiers, used by Alembic.
revision: str = "002_pipeline_runs"
down_revision: Union[str, None] = "001_initial"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "pipeline_runs",
        sa.Column("run_id", sa.String(64), primary_key=True),
        sa.Column("status", sa.String(16), nullable=False, server_default="running"),
        sa.Column("thread_id", sa.String(128), nullable=True),
        sa.Column("langfuse_trace_id", sa.String(128), nullable=True),
        sa.Column("langsmith_run_id", sa.String(128), nullable=True),
        sa.Column("events_accepted", sa.Integer, nullable=False, server_default="0"),
        sa.Column("events_skipped", sa.Integer, nullable=False, server_default="0"),
        sa.Column("agents_created", sa.Integer, nullable=False, server_default="0"),
        sa.Column("risk_findings", sa.Integer, nullable=False, server_default="0"),
        sa.Column("policies_generated", sa.Integer, nullable=False, server_default="0"),
        sa.Column("errors_count", sa.Integer, nullable=False, server_default="0"),
        sa.Column("metadata", JSONB, nullable=False, server_default="{}"),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index("ix_pipeline_runs_status", "pipeline_runs", ["status"])
    op.create_index("ix_pipeline_runs_started_at", "pipeline_runs", ["started_at"])
    op.create_index(
        "ix_pipeline_runs_langfuse_trace",
        "pipeline_runs",
        ["langfuse_trace_id"],
    )


def downgrade() -> None:
    op.drop_table("pipeline_runs")
