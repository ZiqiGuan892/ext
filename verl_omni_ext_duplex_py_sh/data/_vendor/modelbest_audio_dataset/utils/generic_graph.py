#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: generic_graph.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-07-22
描述: 一个通用的、类型安全的图封装，基于 networkx。
"""
from __future__ import annotations

from typing import Any, Callable, Dict, Generic, List, Tuple, TypeVar

import networkx as nx
from pydantic import BaseModel, ConfigDict

NodeType = TypeVar("NodeType")


class ShortestPath(BaseModel, Generic[NodeType]):
    """表示两个节点之间的最短路径信息。"""
    model_config = ConfigDict(arbitrary_types_allowed=True)
    source: NodeType
    target: NodeType
    cost: float
    path: List[Tuple[NodeType, str]]  # 节点和导致下一个节点的边的元信息(例如 backend_name)


class GenericGraph(Generic[NodeType]):
    """
    一个通用的有向图封装，提供类型安全的操作。

    这个类封装了 networkx.DiGraph，并使用泛型来确保节点类型的正确性，
    避免了直接使用 networkx 时可能出现的类型追踪问题。
    """

    def __init__(self, node_id_getter: Callable[[NodeType], str]):
        """
        初始化一个 GenericGraph。

        Args:
            node_id_getter: 一个函数，接收一个节点并返回其唯一的字符串标识符。
        """
        self._graph = nx.DiGraph()
        self._node_id_getter: Callable[[NodeType], str] = node_id_getter
        self._shortest_paths: Dict[Tuple[NodeType,
                                         NodeType], ShortestPath[NodeType]] = {}
        self._paths_calculated: bool = False
        self._nodes: Dict[str, NodeType] = {}

    @property
    def is_paths_calculated(self) -> bool:
        """检查最短路径是否已经被计算和缓存。"""
        return self._paths_calculated

    def invalidate_paths(self) -> None:
        """将最短路径缓存标记为无效，以便在下次请求时重新计算。"""
        self._paths_calculated = False
        self._shortest_paths.clear()

    def add_node(self, node: NodeType) -> None:
        """向图中添加一个节点。"""
        node_id = self._node_id_getter(node)
        if node_id not in self._nodes:
            self._nodes[node_id] = node
            self._graph.add_node(node)
            self.invalidate_paths()

    def add_edge(self, source: NodeType, target: NodeType, **attrs: Any) -> None:
        """
        向图中添加一条边。

        Args:
            source: 源节点。
            target: 目标节点。
            **attrs: 附加到边上的任意属性 (例如, weight, backend_name)。
        """
        self.add_node(source)
        self.add_node(target)
        self._graph.add_edge(source, target, **attrs)
        self.invalidate_paths()

    def get_node(self, node_id: str) -> NodeType | None:
        """通过 ID 获取节点。"""
        return self._nodes.get(node_id)

    def get_node_id(self, node: NodeType) -> str:
        """获取节点的ID。"""
        return self._node_id_getter(node)

    def update_edge_attributes(self, source: NodeType, target: NodeType, **attrs: Any) -> None:
        """更新图中一条边的属性。"""
        if self._graph.has_edge(source, target):
            # In networkx 2.x, nx.set_edge_attributes expects a dict of dicts for attrs.
            # For a single edge, we wrap it.
            nx.set_edge_attributes(self._graph, {(source, target): attrs})
            self.invalidate_paths()

    @property
    def edges(self) -> List[Tuple[NodeType, NodeType, Dict[str, Any]]]:
        """以 (u, v, data) 的形式返回图中所有边的列表。"""
        # We need to cast here because networkx doesn't know about our NodeType
        return list(self._graph.edges(data=True))

    def find_all_shortest_paths(self, weight: str = 'weight') -> None:
        """
        使用 Dijkstra 算法计算图中所有节点对之间的最短路径。

        Args:
            weight: 用于计算路径长度的边属性的名称。
        """
        if self._paths_calculated:
            return

        print("\n--- Finding All Shortest Paths ---")
        try:
            path_lengths = dict(nx.all_pairs_dijkstra_path_length(
                self._graph, weight=weight))
            paths = dict(nx.all_pairs_dijkstra_path(
                self._graph, weight=weight))
        except nx.NetworkXError as e:
            print(
                f"Could not compute shortest paths. Maybe the graph is disconnected? Error: {e}")
            self._paths_calculated = True  # Mark as calculated to avoid retries
            return

        self._shortest_paths.clear()
        nodes = list(self._graph.nodes)
        for source in nodes:
            for target in nodes:
                if source == target or target not in paths.get(source, {}):
                    continue

                cost = path_lengths[source][target]
                if cost == float('inf'):
                    continue

                path_nodes = paths[source][target]
                detailed_path = []
                for i in range(len(path_nodes) - 1):
                    u, v = path_nodes[i], path_nodes[i + 1]
                    edge_data = self._graph.get_edge_data(u, v, {})
                    backend = edge_data.get('backend_name', 'unknown')
                    detailed_path.append((u, backend))

                if path_nodes:
                    detailed_path.append((path_nodes[-1], 'end'))

                self._shortest_paths[(source, target)] = ShortestPath(
                    source=source, target=target, cost=cost, path=detailed_path
                )
        print("--- Path Finding Finished ---")
        self._paths_calculated = True

    def get_shortest_path(self, source: NodeType, target: NodeType, weight: str = 'weight') -> ShortestPath[NodeType] | None:
        """
        获取两个节点之间的最短路径。如果需要，会先计算所有路径。
        """
        if not self._paths_calculated:
            self.find_all_shortest_paths(weight=weight)
        return self._shortest_paths.get((source, target))
