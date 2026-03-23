"""
Milvus 向量数据库管理服务
"""

import asyncio
from typing import Any

from pymilvus import (
    MilvusClient,
    DataType,
    FieldSchema,
    CollectionSchema,
)
from pymilvus.exceptions import MilvusException
from app.core.logger_config import logger

from app.config.app_config import app_config
from app.schemas.code import CodeSnippet
from app.schemas.project_status import ProjectIndexStatus
from app.decorators.retry import async_retry


class MilvusService:
    """Milvus 向量数据库服务"""

    # Collection 名称常量
    PROJECT_STATUS_COLLECTION = "project_index_status"

    _DEFAULT_OUTPUT_FIELDS = [
        "project_name",
        "file_path",
        "symbol_name",
        "language",
        "start_line",
        "end_line",
        "content",
        "summary",
        "use_count",
    ]

    def __init__(self):
        self.config = app_config.milvus
        self.client: MilvusClient | None = None
        self.collection_name = self.config.collection_name
        self.vector_dim = self.config.vector_dimension
        self._status_collection_loaded = False

    def __enter__(self):
        """上下文管理器：进入时连接"""
        self.connect()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """上下文管理器：退出时关闭连接"""
        self.close()
        return False

    def connect(self):
        """连接到 Milvus 数据库"""
        try:
            self.client = MilvusClient(
                uri=self.config.uri,
                user=self.config.username,
                password=self.config.password,
                db_name=self.config.database,
                timeout=self.config.timeout,
            )
            logger.info(f"成功连接到 Milvus 数据库: {self.config.uri}")
        except Exception as e:
            logger.error(f"连接 Milvus 失败: {e}")
            raise

    @staticmethod
    def _escape_filter_value(value: str) -> str:
        """转义 Milvus filter 表达式中的特殊字符"""
        return value.replace("\\", "\\\\").replace('"', '\\"')

    def _ensure_connected(self):
        """确保已连接到数据库"""
        if not self.client:
            self.connect()

    def create_collection(self, drop_existing: bool = False):
        """
        创建代码片段集合

        Args:
            drop_existing: 是否删除已存在的集合
        """
        self._ensure_connected()

        try:
            if self.client.has_collection(self.collection_name):
                if drop_existing:
                    logger.info(f"删除已存在的集合: {self.collection_name}")
                    self.client.drop_collection(self.collection_name)
                else:
                    logger.info(f"集合已存在: {self.collection_name}")
                    return

            fields = [
                FieldSchema(
                    name="id", dtype=DataType.INT64,
                    is_primary=True, auto_id=True, description="主键ID",
                ),
                FieldSchema(
                    name="embedding", dtype=DataType.FLOAT_VECTOR,
                    dim=self.vector_dim, description="代码向量",
                ),
                FieldSchema(
                    name="project_name", dtype=DataType.VARCHAR,
                    max_length=50, description="项目名称",
                ),
                FieldSchema(
                    name="file_path", dtype=DataType.VARCHAR,
                    max_length=1024, description="代码文件路径",
                ),
                FieldSchema(
                    name="symbol_name", dtype=DataType.VARCHAR,
                    max_length=256, description="类名/函数名",
                ),
                FieldSchema(
                    name="language", dtype=DataType.VARCHAR,
                    max_length=32, description="编程语言",
                ),
                FieldSchema(
                    name="start_line", dtype=DataType.INT64,
                    description="代码起始行",
                ),
                FieldSchema(
                    name="end_line", dtype=DataType.INT64,
                    description="代码结束行",
                ),
                FieldSchema(
                    name="content", dtype=DataType.VARCHAR,
                    max_length=65535, description="代码原文",
                ),
                FieldSchema(
                    name="summary", dtype=DataType.VARCHAR,
                    max_length=1024, description="函数摘要/Docstring",
                ),
                FieldSchema(
                    name="last_updated", dtype=DataType.INT64,
                    description="时间戳",
                ),
                FieldSchema(
                    name="use_count", dtype=DataType.INT64,
                    description="成功修复被采纳次数",
                ),
                FieldSchema(
                    name="summary_embedding", dtype=DataType.FLOAT_VECTOR,
                    dim=self.vector_dim, description="摘要向量",
                ),
            ]

            schema = CollectionSchema(
                fields=fields,
                description="代码片段向量集合",
                enable_dynamic_field=False,
            )

            index_params = self.client.prepare_index_params()
            index_params.add_index(
                field_name="embedding",
                index_type="AUTOINDEX",
                metric_type="COSINE",
            )
            index_params.add_index(
                field_name="summary_embedding",
                index_type="AUTOINDEX",
                metric_type="COSINE",
            )

            self.client.create_collection(
                collection_name=self.collection_name,
                schema=schema,
                index_params=index_params,
            )

            logger.info(f"成功创建集合: {self.collection_name}")

        except Exception as e:
            logger.error(f"创建集合失败: {e}")
            raise

    async def delete_by_file_path(self, file_path: str, project_name: str) -> int:
        """
        根据文件路径删除代码片段（用于重新索引前清理旧数据）

        Args:
            file_path: 文件相对路径
            project_name: 项目名称

        Returns:
            删除的记录数
        """
        self._ensure_connected()

        try:
            safe_path = self._escape_filter_value(file_path)
            safe_name = self._escape_filter_value(project_name)
            filter_expr = (
                f'file_path == "{safe_path}" && project_name == "{safe_name}"'
            )

            results = await asyncio.to_thread(
                self.client.query,
                collection_name=self.collection_name,
                filter=filter_expr,
                output_fields=["id"],
            )

            if not results:
                return 0

            ids = [str(r["id"]) for r in results]

            await asyncio.to_thread(
                self.client.delete,
                collection_name=self.collection_name,
                ids=ids,
            )

            logger.info(f"删除了 {len(ids)} 条旧记录: {file_path}")
            return len(ids)

        except Exception as e:
            logger.error(f"删除代码片段失败: {e}")
            raise

    async def upsert_snippets(self, snippets: list[CodeSnippet]) -> list[int]:
        """
        批量更新代码片段（先查旧 ID → 插入新数据 → 删除旧记录）

        采用"先插后删"策略：插入失败时不会丢失旧数据，
        删除失败时最多产生短暂重复而非数据丢失。

        Args:
            snippets: 代码片段列表

        Returns:
            插入的记录ID列表
        """
        self._ensure_connected()

        try:
            if not snippets:
                return []

            # 1. 收集涉及的 (file_path, project_name) 组合，查询旧记录 ID
            file_keys: set[tuple[str, str]] = set()
            for snippet in snippets:
                file_keys.add((snippet.file_path, snippet.project_name))

            old_ids: list[str] = []
            for file_path, project_name in file_keys:
                safe_path = self._escape_filter_value(file_path)
                safe_name = self._escape_filter_value(project_name)
                filter_expr = (
                    f'file_path == "{safe_path}" && project_name == "{safe_name}"'
                )
                results = await asyncio.to_thread(
                    self.client.query,
                    collection_name=self.collection_name,
                    filter=filter_expr,
                    output_fields=["id"],
                )
                old_ids.extend(str(r["id"]) for r in results)

            # 2. 先插入新数据
            new_ids = await self.insert_snippets(snippets)

            # 3. 再删除旧记录
            if old_ids:
                await asyncio.to_thread(
                    self.client.delete,
                    collection_name=self.collection_name,
                    ids=old_ids,
                )
                logger.info(f"清理了 {len(old_ids)} 条旧记录")

            return new_ids

        except Exception as e:
            logger.error(f"Upsert 操作失败: {e}")
            raise

    async def insert_snippets(self, snippets: list[CodeSnippet]) -> list[int]:
        """
        批量插入代码片段（不检查重复，直接插入）

        Args:
            snippets: 代码片段列表

        Returns:
            插入的记录ID列表
        """
        self._ensure_connected()

        try:
            data = []
            for snippet in snippets:
                if not snippet.embedding:
                    raise ValueError(
                        f"代码片段缺少向量: {snippet.file_path}:{snippet.symbol_name}"
                    )
                if not snippet.summary_embedding:
                    raise ValueError(
                        f"代码片段缺少摘要向量: {snippet.file_path}:{snippet.symbol_name}"
                    )

                data.append(
                    {
                        "embedding": snippet.embedding,
                        "summary_embedding": snippet.summary_embedding,
                        "project_name": snippet.project_name,
                        "file_path": snippet.file_path,
                        "symbol_name": snippet.symbol_name,
                        "language": snippet.language,
                        "start_line": snippet.start_line,
                        "end_line": snippet.end_line,
                        "content": snippet.content,
                        "summary": snippet.summary or "",
                        "last_updated": snippet.last_updated,
                        "use_count": snippet.use_count,
                    }
                )

            result = await asyncio.to_thread(
                self.client.insert,
                collection_name=self.collection_name,
                data=data,
            )

            logger.info(f"成功插入 {len(snippets)} 条代码片段")
            return result.get("ids", [])

        except Exception as e:
            logger.error(f"插入代码片段失败: {e}")
            raise

    # ==================== 向量搜索 ====================

    @async_retry(
        max_retries=app_config.milvus.max_retries,
        retriable_exceptions=(MilvusException, TimeoutError, ConnectionError),
    )
    async def _vector_search(
        self,
        query_vector: list[float],
        anns_field: str,
        top_k: int = 10,
        filter_expr: str | None = None,
        output_fields: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """
        向量相似度搜索（内部实现，自动重试连接错误）

        Args:
            query_vector: 查询向量
            anns_field: 向量字段名（"embedding" 或 "summary_embedding"）
            top_k: 返回前K个最相似的结果
            filter_expr: 过滤表达式
            output_fields: 需要返回的字段列表

        Returns:
            搜索结果列表
        """
        self._ensure_connected()

        try:
            if output_fields is None:
                output_fields = list(self._DEFAULT_OUTPUT_FIELDS)

            results = await asyncio.to_thread(
                self.client.search,
                collection_name=self.collection_name,
                data=[query_vector],
                anns_field=anns_field,
                limit=top_k,
                filter=filter_expr,
                output_fields=output_fields,
            )

            formatted_results = []
            for hits in results:
                for hit in hits:
                    formatted_results.append(
                        {
                            "id": hit.get("id"),
                            "distance": hit.get("distance"),
                            "entity": hit.get("entity", {}),
                        }
                    )

            logger.info(
                f"向量搜索完成 (field={anns_field})，返回 {len(formatted_results)} 条结果"
            )
            return formatted_results

        except Exception as e:
            logger.error(f"向量搜索失败: {e}")
            raise

    async def search_similar_code(
        self,
        query_vector: list[float],
        top_k: int = 10,
        filter_expr: str | None = None,
        output_fields: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """使用代码向量进行相似度搜索"""
        return await self._vector_search(
            query_vector, "embedding", top_k, filter_expr, output_fields
        )

    async def search_by_summary(
        self,
        query_vector: list[float],
        top_k: int = 10,
        filter_expr: str | None = None,
        output_fields: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """使用摘要向量进行相似度搜索"""
        return await self._vector_search(
            query_vector, "summary_embedding", top_k, filter_expr, output_fields
        )

    def close(self):
        """关闭连接"""
        if self.client:
            self.client.close()
            self._status_collection_loaded = False
            logger.info("已关闭 Milvus 连接")

    # ==================== 项目索引状态管理 ====================

    def create_project_status_collection(self, drop_existing: bool = False):
        """
        创建项目索引状态集合

        Args:
            drop_existing: 是否删除已存在的集合
        """
        self._ensure_connected()

        try:
            collection_name = self.PROJECT_STATUS_COLLECTION

            if self.client.has_collection(collection_name):
                if drop_existing:
                    logger.info(f"删除已存在的集合: {collection_name}")
                    self.client.drop_collection(collection_name)
                    self._status_collection_loaded = False
                else:
                    logger.info(f"集合已存在: {collection_name}")
                    return

            fields = [
                FieldSchema(
                    name="id", dtype=DataType.INT64,
                    is_primary=True, auto_id=True, description="主键ID",
                ),
                FieldSchema(
                    name="_placeholder_vector", dtype=DataType.FLOAT_VECTOR,
                    dim=2, description="占位向量（Milvus 强制要求）",
                ),
                FieldSchema(
                    name="project_name", dtype=DataType.VARCHAR,
                    max_length=100, description="项目名称（唯一标识）",
                ),
                FieldSchema(
                    name="last_indexed_commit", dtype=DataType.VARCHAR,
                    max_length=64, description="上次索引的 commit hash",
                ),
                FieldSchema(
                    name="last_indexed_at", dtype=DataType.INT64,
                    description="上次索引时间戳（秒）",
                ),
                FieldSchema(
                    name="total_snippets", dtype=DataType.INT64,
                    description="索引的代码片段总数",
                ),
                FieldSchema(
                    name="index_version", dtype=DataType.INT64,
                    description="索引版本号",
                ),
            ]

            schema = CollectionSchema(
                fields=fields,
                description="项目索引状态集合",
                enable_dynamic_field=False,
            )

            index_params = self.client.prepare_index_params()
            index_params.add_index(
                field_name="_placeholder_vector",
                index_type="AUTOINDEX",
                metric_type="COSINE",
            )

            self.client.create_collection(
                collection_name=collection_name,
                schema=schema,
                index_params=index_params,
            )

            self.client.load_collection(collection_name)
            self._status_collection_loaded = True

            logger.info(f"成功创建并加载项目状态集合: {collection_name}")

        except Exception as e:
            logger.error(f"创建项目状态集合失败: {e}")
            raise

    async def _ensure_project_status_loaded(self):
        """确保 project_index_status 集合已建索引并加载到内存"""
        if self._status_collection_loaded:
            return

        collection_name = self.PROJECT_STATUS_COLLECTION

        def _do():
            indexes = self.client.list_indexes(collection_name)
            if not indexes:
                logger.info(f"为 {collection_name} 补建占位向量索引")
                index_params = self.client.prepare_index_params()
                index_params.add_index(
                    field_name="_placeholder_vector",
                    index_type="AUTOINDEX",
                    metric_type="COSINE",
                )
                self.client.create_index(
                    collection_name=collection_name,
                    index_params=index_params,
                )
            self.client.load_collection(collection_name)

        try:
            await asyncio.to_thread(_do)
            self._status_collection_loaded = True
        except Exception as e:
            logger.error(f"加载项目状态集合失败: {e}")
            raise

    async def get_project_status(self, project_name: str) -> ProjectIndexStatus | None:
        """
        获取项目索引状态

        Args:
            project_name: 项目名称

        Returns:
            项目索引状态，不存在则返回 None
        """
        self._ensure_connected()

        try:
            collection_name = self.PROJECT_STATUS_COLLECTION

            has = await asyncio.to_thread(
                self.client.has_collection, collection_name
            )
            if not has:
                logger.info(f"项目状态集合不存在，正在创建: {collection_name}")
                await asyncio.to_thread(self.create_project_status_collection)
                return None

            await self._ensure_project_status_loaded()

            safe_name = self._escape_filter_value(project_name)
            filter_expr = f'project_name == "{safe_name}"'
            results = await asyncio.to_thread(
                self.client.query,
                collection_name=collection_name,
                filter=filter_expr,
                output_fields=[
                    "id",
                    "project_name",
                    "last_indexed_commit",
                    "last_indexed_at",
                    "total_snippets",
                    "index_version",
                ],
            )

            if not results:
                logger.info(f"项目 {project_name} 尚未索引")
                return None

            record = results[0]
            return ProjectIndexStatus(
                id=record.get("id"),
                project_name=record.get("project_name"),
                last_indexed_commit=record.get("last_indexed_commit"),
                last_indexed_at=record.get("last_indexed_at"),
                total_snippets=record.get("total_snippets", 0),
                index_version=record.get("index_version", 1),
            )

        except Exception as e:
            logger.error(f"获取项目状态失败: {e}")
            return None

    async def upsert_project_status(self, status: ProjectIndexStatus) -> bool:
        """
        更新或插入项目索引状态（先插后删）

        Args:
            status: 项目索引状态

        Returns:
            是否成功
        """
        self._ensure_connected()

        try:
            collection_name = self.PROJECT_STATUS_COLLECTION

            has = await asyncio.to_thread(
                self.client.has_collection, collection_name
            )
            if not has:
                await asyncio.to_thread(self.create_project_status_collection)

            await self._ensure_project_status_loaded()

            # 查询旧记录 ID
            safe_name = self._escape_filter_value(status.project_name)
            filter_expr = f'project_name == "{safe_name}"'
            existing = await asyncio.to_thread(
                self.client.query,
                collection_name=collection_name,
                filter=filter_expr,
                output_fields=["id"],
            )

            old_ids = [str(r["id"]) for r in existing] if existing else []

            # 先插入新记录
            data = [
                {
                    "_placeholder_vector": [0.0, 0.0],
                    "project_name": status.project_name,
                    "last_indexed_commit": status.last_indexed_commit,
                    "last_indexed_at": status.last_indexed_at,
                    "total_snippets": status.total_snippets,
                    "index_version": status.index_version,
                }
            ]

            await asyncio.to_thread(
                self.client.insert,
                collection_name=collection_name,
                data=data,
            )

            # 再删除旧记录
            if old_ids:
                await asyncio.to_thread(
                    self.client.delete,
                    collection_name=collection_name,
                    ids=old_ids,
                )

            logger.info(
                f"更新项目状态: {status.project_name}, "
                f"commit={status.last_indexed_commit[:8]}..., "
                f"snippets={status.total_snippets}"
            )
            return True

        except Exception as e:
            logger.error(f"更新项目状态失败: {e}")
            return False

    async def delete_project_status(self, project_name: str) -> bool:
        """
        删除项目索引状态

        Args:
            project_name: 项目名称

        Returns:
            是否成功
        """
        self._ensure_connected()

        try:
            collection_name = self.PROJECT_STATUS_COLLECTION

            has = await asyncio.to_thread(
                self.client.has_collection, collection_name
            )
            if not has:
                return True

            await self._ensure_project_status_loaded()

            safe_name = self._escape_filter_value(project_name)
            filter_expr = f'project_name == "{safe_name}"'
            existing = await asyncio.to_thread(
                self.client.query,
                collection_name=collection_name,
                filter=filter_expr,
                output_fields=["id"],
            )

            if existing:
                ids = [str(r["id"]) for r in existing]
                await asyncio.to_thread(
                    self.client.delete,
                    collection_name=collection_name,
                    ids=ids,
                )
                logger.info(f"删除项目 {project_name} 的状态记录")

            return True

        except Exception as e:
            logger.error(f"删除项目状态失败: {e}")
            return False

    async def count_project_snippets(self, project_name: str) -> int:
        """
        统计项目的代码片段数量

        Args:
            project_name: 项目名称

        Returns:
            代码片段数量
        """
        self._ensure_connected()

        try:
            safe_name = self._escape_filter_value(project_name)
            filter_expr = f'project_name == "{safe_name}"'
            results = await asyncio.to_thread(
                self.client.query,
                collection_name=self.collection_name,
                filter=filter_expr,
                output_fields=["count(*)"],
            )
            if results:
                return results[0].get("count(*)", 0)
            return 0

        except Exception as e:
            logger.error(f"统计项目片段数量失败: {e}")
            return 0


# 全局单例
milvus_service = MilvusService()
