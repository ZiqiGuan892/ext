#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DataLoader 统计监控服务（Redis 版）

每秒从 Redis 读取 mbdataset:{master_addr}:rank:* 数据，通过 Web 界面展示。

时间戳计算:
    客户端不记录时间戳，服务端通过 Redis TTL 机制计算写入时间:
    - 客户端在数据中包含 key_expire_seconds（过期时间）
    - 服务端读取时获取 key 的剩余 TTL
    - 写入时间 = 当前时间 - (key_expire_seconds - 剩余TTL)

启动方式:
    python stats_server.py --port 8765 --master-addr 10.0.0.1
    python stats_server.py --port 8765 --redis-host localhost --redis-port 6379 --master-addr 10.0.0.1

环境变量:
    MB_STATS_REDIS_HOST: Redis 主机地址（默认 localhost）
    MB_STATS_REDIS_PORT: Redis 端口（默认 6379）
    MB_STATS_REDIS_DB: Redis 数据库（默认 0）
    MASTER_ADDR: 训练 master 地址（用于区分不同训练实例）
"""
from __future__ import annotations

import json
import time
import os
import threading
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse
import argparse

try:
    import redis
    REDIS_AVAILABLE = True
except ImportError:
    REDIS_AVAILABLE = False


class StatsReader:
    """从 Redis 读取统计数据"""
    
    def __init__(self, redis_host: str = "localhost", redis_port: int = 6379, 
                 redis_db: int = 0, master_addr: str = "localhost"):
        self.redis_host = redis_host
        self.redis_port = redis_port
        self.redis_db = redis_db
        self.master_addr = master_addr
        # Redis key 前缀：mbdataset:{master_addr}:rank:
        self.redis_key_prefix = f"mbdataset:{master_addr}:rank:"
        
        self._lock = threading.Lock()
        self._cache = {}
        self._last_update = 0
        self._redis_client = None
        
        # 初始化 Redis 连接
        self._init_redis()
        
        # 后台刷新线程
        self._stop_event = threading.Event()
        self._refresh_thread = threading.Thread(target=self._refresh_loop, daemon=True)
        self._refresh_thread.start()
    
    def _init_redis(self):
        """初始化 Redis 连接"""
        if not REDIS_AVAILABLE:
            print("[StatsReader] 警告：redis 库未安装，请运行 pip install redis")
            return
        try:
            self._redis_client = redis.Redis(
                host=self.redis_host, 
                port=self.redis_port, 
                db=self.redis_db, 
                decode_responses=True
            )
            self._redis_client.ping()
            print(f"[StatsReader] Redis 连接成功: {self.redis_host}:{self.redis_port}")
            print(f"[StatsReader] 监控训练实例: {self.master_addr}")
            print(f"[StatsReader] Key 前缀: {self.redis_key_prefix}*")
        except Exception as e:
            print(f"[StatsReader] Redis 连接失败: {e}")
            self._redis_client = None
    
    def _refresh_loop(self):
        """后台刷新循环"""
        while not self._stop_event.is_set():
            try:
                self._read_all_keys()
            except Exception as e:
                print(f"[StatsReader] 读取错误: {e}")
            self._stop_event.wait(10.0)
    
    def _read_all_keys(self):
        """读取所有 mbdataset:{master_addr}:rank:* 的 key"""
        if not self._redis_client:
            return
        
        try:
            # 使用 SCAN 获取所有匹配的 key
            pattern = f"{self.redis_key_prefix}*"
            keys = []
            cursor = 0
            while True:
                cursor, batch = self._redis_client.scan(cursor, match=pattern, count=100)
                keys.extend(batch)
                if cursor == 0:
                    break
            
            now = time.time()
            new_cache = {}
            for key in keys:
                try:
                    json_data = self._redis_client.get(key)
                    if json_data:
                        data = json.loads(json_data)
                        rank = data.get('rank', -1)
                        
                        # 通过 TTL 计算写入时间
                        ttl = self._redis_client.ttl(key)
                        key_expire_seconds = data.get('key_expire_seconds', 3600)
                        if ttl > 0:
                            # 写入时间 = 当前时间 - (过期时间 - 剩余TTL)
                            age = key_expire_seconds - ttl
                            timestamp = now - age
                        else:
                            # TTL 不可用，使用当前时间
                            timestamp = now
                            age = 0
                        
                        data['timestamp'] = timestamp
                        data['age'] = age
                        
                        new_cache[rank] = data
                except Exception:
                    pass
            
            with self._lock:
                self._cache = new_cache
                self._last_update = now
        except Exception:
            pass
    
    def get_all_stats(self) -> dict:
        """获取所有统计数据"""
        with self._lock:
            ranks_data = []
            total_zero_output = 0
            total_high_ratio = 0
            total_datasets = 0
            
            for rank in sorted(self._cache.keys()):
                data = self._cache[rank]
                # 使用 _read_all_keys 中计算的 age 和 timestamp
                age = data.get('age', 0)
                ts = data.get('timestamp', 0)
                is_stale = age > 30  # 超过30秒认为可能有问题（汇报间隔为10秒）
                
                ranks_data.append({
                    'rank': rank,
                    'world_size': data.get('world_size', 1),
                    'zero_output_datasets': data.get('zero_output_datasets', []),
                    'total_zero_output_count': data.get('total_zero_output_count', 0),
                    'high_ratio_datasets': data.get('high_ratio_datasets', []),
                    'total_high_ratio_count': data.get('total_high_ratio_count', 0),
                    'total_datasets_with_input': data.get('total_datasets_with_input', 0),
                    'last_update': ts,
                    'age': age,
                    'is_stale': is_stale,
                })
                
                total_zero_output += data.get('total_zero_output_count', 0)
                total_high_ratio += data.get('total_high_ratio_count', 0)
                total_datasets += data.get('total_datasets_with_input', 0)
            
            return {
                'timestamp': time.time(),
                'redis_info': f"{self.redis_host}:{self.redis_port}",
                'master_addr': self.master_addr,
                'ranks': ranks_data,
                'summary': {
                    'active_ranks': len(self._cache),
                    'total_zero_output': total_zero_output,
                    'total_high_ratio': total_high_ratio,
                    'total_datasets': total_datasets,
                }
            }
    
    def stop(self):
        self._stop_event.set()
        self._refresh_thread.join(timeout=2)


# 全局 reader 实例
reader: StatsReader = None


class StatsHandler(BaseHTTPRequestHandler):
    """HTTP 请求处理器"""
    
    def log_message(self, format, *args):
        pass
    
    def _send_json(self, data: dict, status: int = 200):
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Access-Control-Allow-Origin', '*')
        self.end_headers()
        self.wfile.write(json.dumps(data, ensure_ascii=False).encode('utf-8'))
    
    def _send_html(self, html: str, status: int = 200):
        self.send_response(status)
        self.send_header('Content-Type', 'text/html; charset=utf-8')
        self.end_headers()
        self.wfile.write(html.encode('utf-8'))
    
    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path
        
        if path == '/' or path == '/index.html':
            self._serve_dashboard()
        elif path == '/api/stats':
            stats = reader.get_all_stats()
            self._send_json(stats)
        elif path == '/api/health':
            self._send_json({'status': 'ok', 'timestamp': time.time()})
        else:
            self._send_json({'error': 'Not found'}, 404)
    
    def _serve_dashboard(self):
        """提供监控面板 HTML"""
        html = '''<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>DataLoader 监控 - 数据集问题追踪</title>
    <style>
        * { box-sizing: border-box; margin: 0; padding: 0; }
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
            min-height: 100vh;
            color: #e0e0e0;
            padding: 20px;
        }
        .header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 20px;
            padding: 15px 20px;
            background: rgba(255,255,255,0.05);
            border-radius: 12px;
        }
        .header h1 {
            font-size: 1.4rem;
            background: linear-gradient(90deg, #00d4ff, #7b2cbf);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        .header .log-dir {
            font-size: 0.85rem;
            color: #888;
            font-family: monospace;
        }
        .refresh-indicator {
            display: flex;
            align-items: center;
            gap: 8px;
            font-size: 0.85rem;
            color: #888;
        }
        .refresh-dot {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background: #28a745;
            animation: blink 1s infinite;
        }
        @keyframes blink {
            0%, 100% { opacity: 1; }
            50% { opacity: 0.3; }
        }
        .status-bar {
            display: flex;
            gap: 20px;
            margin-bottom: 20px;
            flex-wrap: wrap;
        }
        .status-card {
            flex: 1;
            min-width: 150px;
            padding: 20px;
            background: rgba(255,255,255,0.05);
            border-radius: 12px;
        }
        .status-card h3 {
            font-size: 0.85rem;
            color: #888;
            margin-bottom: 8px;
        }
        .status-card .value {
            font-size: 2rem;
            font-weight: 600;
        }
        .status-card.success .value { color: #28a745; }
        .status-card.danger .value { color: #dc3545; }
        
        .rank-section {
            margin-bottom: 20px;
            padding: 20px;
            background: rgba(255,255,255,0.05);
            border-radius: 12px;
        }
        .rank-header {
            display: flex;
            align-items: center;
            gap: 15px;
            margin-bottom: 15px;
            flex-wrap: wrap;
        }
        .rank-badge {
            padding: 6px 16px;
            background: linear-gradient(135deg, #00d4ff 0%, #7b2cbf 100%);
            border-radius: 20px;
            font-weight: 600;
        }
        .rank-badge.has-issues {
            background: linear-gradient(135deg, #dc3545 0%, #ff6b6b 100%);
        }
        .rank-info {
            color: #888;
            font-size: 0.9rem;
        }
        .rank-info .issue-count {
            color: #dc3545;
            font-weight: bold;
        }
        .stale-warning {
            color: #ffc107;
            font-size: 0.85rem;
        }
        
        .dataset-table {
            width: 100%;
            border-collapse: collapse;
            margin-top: 10px;
        }
        .dataset-table th, .dataset-table td {
            padding: 10px 15px;
            text-align: left;
            border-bottom: 1px solid rgba(255,255,255,0.1);
        }
        .dataset-table th {
            color: #888;
            font-size: 0.8rem;
            text-transform: uppercase;
            font-weight: 600;
        }
        .dataset-table td.name {
            font-family: monospace;
            color: #ff6b6b;
        }
        .dataset-table td.number {
            font-family: monospace;
            text-align: right;
        }
        .dataset-table tr:hover {
            background: rgba(255,255,255,0.03);
        }
        .zero-badge {
            display: inline-block;
            padding: 2px 8px;
            background: rgba(220, 53, 69, 0.3);
            border-radius: 4px;
            color: #dc3545;
            font-size: 0.8rem;
        }
        .ratio-badge {
            display: inline-block;
            padding: 2px 8px;
            background: rgba(255, 193, 7, 0.3);
            border-radius: 4px;
            color: #ffc107;
            font-size: 0.8rem;
        }
        .ratio-value {
            font-weight: bold;
            color: #ffc107;
        }
        
        .no-issues {
            color: #28a745;
            font-size: 0.9rem;
            padding: 10px 0;
        }
        
        .empty-state {
            text-align: center;
            padding: 60px 20px;
            color: #666;
        }
        
        .note {
            color: #666;
            font-size: 0.8rem;
            margin-top: 8px;
        }
    </style>
</head>
<body>
    <div class="header">
        <div>
            <h1>🚀 DataLoader 监控 - 数据集问题追踪</h1>
            <div class="log-dir" id="redisInfo">Redis: 加载中...</div>
        </div>
        <div class="refresh-indicator">
            <span class="refresh-dot"></span>
            <span id="lastUpdate">等待数据...</span>
        </div>
    </div>

    <div class="status-bar">
        <div class="status-card success">
            <h3>活跃 Ranks</h3>
            <div class="value" id="activeRanks">0</div>
        </div>
        <div class="status-card">
            <h3>数据集总数</h3>
            <div class="value" id="totalDatasets">0</div>
        </div>
        <div class="status-card" id="zeroCard">
            <h3>⚠️ 零输出数据集</h3>
            <div class="value" id="zeroCount">0</div>
        </div>
        <div class="status-card" id="ratioCard">
            <h3>📊 高Ratio数据集 (>5)</h3>
            <div class="value" id="ratioCount">0</div>
        </div>
    </div>

    <div id="content">
        <div class="empty-state">
            <h3>等待数据...</h3>
            <p>确保训练已启动且日志文件已生成</p>
        </div>
    </div>

    <script>
        function formatNumber(n) {
            if (n >= 1000000) return (n / 1000000).toFixed(1) + 'M';
            if (n >= 1000) return (n / 1000).toFixed(1) + 'K';
            return n;
        }

        function formatTime(ts) {
            const now = Date.now() / 1000;
            const diff = now - ts;
            if (diff < 60) return `${Math.floor(diff)}秒前`;
            if (diff < 3600) return `${Math.floor(diff/60)}分钟前`;
            return `${Math.floor(diff/3600)}小时前`;
        }

        function render(data) {
            const summary = data.summary || {};
            const ranks = data.ranks || [];
            
            // 更新日志目录
            document.getElementById('redisInfo').textContent = 'Master: ' + (data.master_addr || '未知') + ' | Redis: ' + (data.redis_info || '未知');
            
            // 更新状态卡片
            document.getElementById('activeRanks').textContent = summary.active_ranks || 0;
            document.getElementById('totalDatasets').textContent = summary.total_datasets || 0;
            document.getElementById('zeroCount').textContent = summary.total_zero_output || 0;
            document.getElementById('ratioCount').textContent = summary.total_high_ratio || 0;
            
            // 更新零输出卡片样式
            const zeroCard = document.getElementById('zeroCard');
            if (summary.total_zero_output > 0) {
                zeroCard.classList.add('danger');
                zeroCard.classList.remove('success');
            } else {
                zeroCard.classList.remove('danger');
                zeroCard.classList.add('success');
            }
            
            // 更新高 ratio 卡片样式
            const ratioCard = document.getElementById('ratioCard');
            if (summary.total_high_ratio > 0) {
                ratioCard.classList.add('danger');
                ratioCard.classList.remove('success');
            } else {
                ratioCard.classList.remove('danger');
                ratioCard.classList.add('success');
            }
            
            // 更新内容区域
            if (ranks.length === 0) {
                document.getElementById('content').innerHTML = `
                    <div class="empty-state">
                        <h3>暂无数据</h3>
                        <p>确保训练已启动且日志文件已生成</p>
                    </div>
                `;
                return;
            }
            
            let html = '';
            for (const rank of ranks) {
                const hasZeroIssues = rank.total_zero_output_count > 0;
                const hasRatioIssues = rank.total_high_ratio_count > 0;
                const hasIssues = hasZeroIssues || hasRatioIssues;
                const isStale = rank.is_stale;
                const zeroDatasets = rank.zero_output_datasets || [];
                const ratioDatasets = rank.high_ratio_datasets || [];
                
                html += `
                <div class="rank-section">
                    <div class="rank-header">
                        <span class="rank-badge ${hasIssues ? 'has-issues' : ''}">Rank ${rank.rank}</span>
                        <span class="rank-info">
                            数据集总数: <strong>${rank.total_datasets_with_input}</strong>
                            ${hasZeroIssues ? ` | <span class="issue-count">零输出: ${rank.total_zero_output_count}</span>` : ''}
                            ${hasRatioIssues ? ` | <span class="issue-count" style="color:#ffc107">高Ratio: ${rank.total_high_ratio_count}</span>` : ''}
                        </span>
                        ${isStale ? '<span class="stale-warning">⚠️ 数据过期</span>' : ''}
                        <span class="rank-info" style="margin-left: auto;">更新于 ${formatTime(rank.last_update)}</span>
                    </div>
                `;
                
                // 零输出数据集表格
                if (hasZeroIssues && zeroDatasets.length > 0) {
                    html += `
                    <h4 style="color:#dc3545;margin:15px 0 10px 0;font-size:0.9rem;">⚠️ 零输出数据集</h4>
                    <table class="dataset-table">
                        <thead>
                            <tr>
                                <th>数据集名称</th>
                                <th style="text-align:right">输入量</th>
                                <th style="text-align:right">输出量</th>
                                <th>状态</th>
                            </tr>
                        </thead>
                        <tbody>
                    `;
                    for (const ds of zeroDatasets) {
                        html += `
                            <tr>
                                <td class="name">${ds.name}</td>
                                <td class="number">${formatNumber(ds.input)}</td>
                                <td class="number">${formatNumber(ds.output)}</td>
                                <td><span class="zero-badge">零输出</span></td>
                            </tr>
                        `;
                    }
                    html += '</tbody></table>';
                    
                    if (rank.total_zero_output_count > 3) {
                        html += `<p class="note">仅显示输入量最大的前3个，共 ${rank.total_zero_output_count} 个零输出数据集</p>`;
                    }
                }
                
                // 高 Ratio 数据集表格
                if (hasRatioIssues && ratioDatasets.length > 0) {
                    html += `
                    <h4 style="color:#ffc107;margin:15px 0 10px 0;font-size:0.9rem;">📊 高Ratio数据集 (input/output > 5)</h4>
                    <table class="dataset-table">
                        <thead>
                            <tr>
                                <th>数据集名称</th>
                                <th style="text-align:right">输入量</th>
                                <th style="text-align:right">输出量</th>
                                <th style="text-align:right">Ratio</th>
                            </tr>
                        </thead>
                        <tbody>
                    `;
                    for (const ds of ratioDatasets) {
                        html += `
                            <tr>
                                <td class="name">${ds.name}</td>
                                <td class="number">${formatNumber(ds.input)}</td>
                                <td class="number">${formatNumber(ds.output)}</td>
                                <td class="number"><span class="ratio-value">${ds.ratio}x</span></td>
                            </tr>
                        `;
                    }
                    html += '</tbody></table>';
                    
                    if (rank.total_high_ratio_count > 5) {
                        html += `<p class="note">仅显示 Ratio 最大的前5个，共 ${rank.total_high_ratio_count} 个高Ratio数据集</p>`;
                    }
                }
                
                if (!hasIssues) {
                    html += '<p class="no-issues">✅ 所有数据集均正常</p>';
                }
                
                html += '</div>';
            }
            
            document.getElementById('content').innerHTML = html;
        }

        async function fetchStats() {
            try {
                const resp = await fetch('/api/stats');
                const data = await resp.json();
                document.getElementById('lastUpdate').textContent = '刚刚更新';
                render(data);
            } catch (e) {
                console.error('Failed to fetch stats:', e);
            }
        }

        // 定时刷新（每10秒）
        fetchStats();
        setInterval(fetchStats, 10000);
    </script>
</body>
</html>'''
        self._send_html(html)


def run_server(host: str = '0.0.0.0', port: int = 8765, 
               redis_host: str = "localhost", redis_port: int = 6379, redis_db: int = 0,
               master_addr: str = "localhost"):
    """运行监控服务"""
    global reader
    reader = StatsReader(redis_host=redis_host, redis_port=redis_port, redis_db=redis_db,
                         master_addr=master_addr)
    
    server = HTTPServer((host, port), StatsHandler)
    print(f"🚀 DataLoader 监控服务启动")
    print(f"   - Web 界面: http://{host}:{port}/")
    print(f"   - Redis: {redis_host}:{redis_port} (db={redis_db})")
    print(f"   - 监控训练实例: {master_addr}")
    print(f"   - API: http://{host}:{port}/api/stats")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n服务已停止")
        reader.stop()
        server.shutdown()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='DataLoader 监控服务 (Redis 版)')
    parser.add_argument('--host', default='0.0.0.0', help='监听地址')
    parser.add_argument('--port', type=int, default=8765, help='监听端口')
    parser.add_argument('--redis-host', 
                        default=os.environ.get('MB_STATS_REDIS_HOST', 'localhost'), 
                        help='Redis 主机地址')
    parser.add_argument('--redis-port', type=int, 
                        default=int(os.environ.get('MB_STATS_REDIS_PORT', '6379')), 
                        help='Redis 端口')
    parser.add_argument('--redis-db', type=int, 
                        default=int(os.environ.get('MB_STATS_REDIS_DB', '0')), 
                        help='Redis 数据库')
    parser.add_argument('--master-addr', 
                        default=os.environ.get('MASTER_ADDR', 'localhost'), 
                        help='训练 master 地址（用于区分不同训练实例）')
    args = parser.parse_args()
    
    run_server(args.host, args.port, args.redis_host, args.redis_port, args.redis_db, args.master_addr)
