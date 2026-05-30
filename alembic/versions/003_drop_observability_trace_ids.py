"""Drop observability trace ID columns from pipeline_runs.

Revision ID: 003_drop_observability
Revises: 002_pipeline_runs
Create Date: 2026-05-30 00:00:00.000000

Removes the langfuse_trace_id and langsmith_run_id columns
and the langfuse trace index from the pipeline_runs table,
as pipeline-level LLM tracing is no longer used.
"""

from typing import Sequence, Union

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "003_drop_observability"
down_revision: Union[str, None] = "002_pipeline_runs"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.drop_index("ix_pipeline_runs_langfuse_trace", table_name="pipeline_runs")
    op.drop_column("pipeline_runs", "langfuse_trace_id")
    op.drop_column("pipeline_runs", "langsmith_run_id")


def downgrade() -> None:
    import sqlalchemy as sa

    op.add_column(
        "pipeline_runs",
        sa.Column("langsmith_run_id", sa.String(128), nullable=True),
    )
    op.add_column(
        "pipeline_runs",
        sa.Column("langfuse_trace_id", sa.String(128), nullable=True),
    )
    op.create_index(
        "ix_pipeline_runs_langfuse_trace",
        "pipeline_runs",
        ["langfuse_trace_id"],
    )
