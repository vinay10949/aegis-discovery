"""Initial schema — agents, risk_findings, policy_recommendations
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB

# revision identifiers, used by Alembic.
revision: str = "001_initial"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # ── Agents table ────────────────────────────────────────────────
    op.create_table(
        "agents",
        sa.Column("agent_id", sa.String(64), primary_key=True),
        sa.Column("name", sa.String(256), nullable=False),
        sa.Column("type", sa.String(64), nullable=True),
        sa.Column("framework", sa.String(64), nullable=True),
        sa.Column("capabilities", JSONB, nullable=False, server_default="[]"),
        sa.Column("risk_score", sa.Integer, nullable=False, server_default="0"),
        sa.Column("risk_tier", sa.String(16), nullable=False, server_default="low"),
        sa.Column("first_seen", sa.DateTime(timezone=True), nullable=False),
        sa.Column("last_seen", sa.DateTime(timezone=True), nullable=False),
        sa.Column("source_types", JSONB, nullable=False, server_default="[]"),
        sa.Column("metadata", JSONB, nullable=False, server_default="{}"),
    )
    op.create_index("ix_agents_nhi_id", "agents", ["metadata"], postgresql_using="gin")
    op.create_index("ix_agents_risk_tier", "agents", ["risk_tier"])
    op.create_index("ix_agents_last_seen", "agents", ["last_seen"])

    # ── Risk Findings table ─────────────────────────────────────────
    op.create_table(
        "risk_findings",
        sa.Column("finding_id", sa.String(64), primary_key=True),
        sa.Column("agent_id", sa.String(64), nullable=False, index=True),
        sa.Column("rule_id", sa.String(64), nullable=False),
        sa.Column("severity", sa.String(16), nullable=False),
        sa.Column("description", sa.Text, nullable=False),
        sa.Column("evidence", JSONB, nullable=False, server_default="{}"),
        sa.Column("timestamp", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_risk_findings_agent_rule", "risk_findings", ["agent_id", "rule_id"])

    # ── Policy Recommendations table ────────────────────────────────
    op.create_table(
        "policy_recommendations",
        sa.Column("policy_id", sa.String(64), primary_key=True),
        sa.Column("agent_id", sa.String(64), nullable=False, index=True),
        sa.Column("policy_name", sa.String(256), nullable=False),
        sa.Column("description", sa.Text, nullable=False),
        sa.Column("rationale", sa.Text, nullable=False),
        sa.Column("evidence_refs", JSONB, nullable=False, server_default="[]"),
        sa.Column("priority", sa.String(16), nullable=False),
    )


def downgrade() -> None:
    op.drop_table("policy_recommendations")
    op.drop_table("risk_findings")
    op.drop_table("agents")
