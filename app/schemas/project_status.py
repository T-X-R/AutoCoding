"""
项目索引状态模型

用于追踪项目的向量索引状态，判断是否需要重新索引。
"""

from pydantic import BaseModel, Field


class ProjectIndexStatus(BaseModel):
    """项目索引状态 - 对应 Milvus project_index_status collection"""

    id: int | None = Field(None, description="主键ID，自增")
    project_name: str = Field(..., description="项目名称（唯一标识）", max_length=100)
    last_indexed_commit: str = Field(..., description="上次索引的 commit hash", max_length=64)
    last_indexed_at: int = Field(..., description="上次索引时间戳（秒）")
    total_snippets: int = Field(default=0, description="索引的代码片段总数", ge=0)
    index_version: int = Field(default=1, description="索引版本号，用于追踪索引格式变化")


class IndexCheckResult(BaseModel):
    """索引检查结果"""

    project_name: str = Field(..., description="项目名称")
    needs_index: bool = Field(..., description="是否需要索引")
    reason: str = Field(..., description="原因说明")
    current_commit: str | None = Field(None, description="当前仓库的 commit hash")
    last_indexed_commit: str | None = Field(None, description="上次索引的 commit hash")
    last_indexed_at: int | None = Field(None, description="上次索引时间戳")
