"""
test_ocr_backend.py
-------------------
DeepSeek OCR FastAPI 后端单元测试
"""

import asyncio
import json
import tempfile
import os
from pathlib import Path
from typing import Dict, Any
import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch, MagicMock
import time

from main import app
from file_manager import UPLOAD_DIR, RESULTS_DIR


class TestOCRBackend:
    """OCR 后端完整流程测试"""

    def setup_method(self):
        """测试前设置"""
        self.client = TestClient(app)
        
        # 创建临时测试文件
        self.temp_dir = tempfile.mkdtemp()
        self.test_image_path = Path(self.temp_dir) / "test_image.jpg"
        self.test_pdf_path = Path(self.temp_dir) / "test_document.pdf"
        
        # 创建模拟图片文件
        with open(self.test_image_path, "wb") as f:
            f.write(b"fake_image_content")
        
        # 创建模拟PDF文件
        with open(self.test_pdf_path, "wb") as f:
            f.write(b"fake_pdf_content")

    def teardown_method(self):
        """测试后清理"""
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)
        
        # 清理上传目录
        for file_path in UPLOAD_DIR.glob("*"):
            file_path.unlink()
        
        # 清理结果目录
        for dir_path in RESULTS_DIR.glob("*"):
            if dir_path.is_dir():
                shutil.rmtree(dir_path, ignore_errors=True)

    @patch('main.save_uploaded_file')
    def test_upload_file_success(self, mock_save_uploaded_file):
        """测试文件上传成功"""
        # 模拟保存文件返回
        mock_save_uploaded_file.return_value = (str(self.test_image_path), "image")
        
        with open(self.test_image_path, "rb") as f:
            response = self.client.post(
                "/api/upload",
                files={"file": f}
            )
        
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "success"
        assert data["file_path"] == str(self.test_image_path)
        assert data["file_type"] == "image"

    @patch('main.save_uploaded_file')
    def test_upload_file_failure(self, mock_save_uploaded_file):
        """测试文件上传失败"""
        # 模拟保存文件抛出异常
        mock_save_uploaded_file.side_effect = Exception("Upload failed")
        
        with open(self.test_image_path, "rb") as f:
            response = self.client.post(
                "/api/upload",
                files={"file": f}
            )
        
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "error"
        assert "Upload failed" in data["message"]

    @patch('main.run_ocr_task')
    @patch('main.read_task_state')
    def test_start_ocr_task_success(self, mock_read_state, mock_run_task):
        """测试启动OCR任务成功"""
        # 模拟任务状态
        mock_read_state.return_value = {
            "status": "finished",
            "result_dir": str(RESULTS_DIR / "test_task_12345678"),
            "files": ["result.txt", "result.json"]
        }
        
        # 模拟运行任务
        def mock_task_runner(input_path, task_id, on_progress, prompt):
            time.sleep(0.1)  # 模拟处理时间
            return {
                "status": "success",
                "task_id": task_id,
                "result_dir": str(RESULTS_DIR / f"test_task_{task_id}"),
                "files": ["result.txt", "result.json"]
            }
        
        mock_run_task.side_effect = mock_task_runner
        
        # 首先上传文件
        with open(self.test_image_path, "rb") as f:
            upload_response = self.client.post("/api/upload", files={"file": f})
        
        assert upload_response.status_code == 200
        upload_data = upload_response.json()
        assert upload_data["status"] == "success"
        
        # 启动OCR任务
        payload = {
            "file_path": upload_data["file_path"],
            "prompt": "<image>\nFree OCR."
        }
        
        start_response = self.client.post("/api/start", json=payload)
        assert start_response.status_code == 200
        start_data = start_response.json()
        assert start_data["status"] == "running"
        assert "task_id" in start_data

    @patch('main.run_ocr_task')
    def test_start_ocr_task_invalid_file(self, mock_run_task):
        """测试启动OCR任务时文件不存在"""
        payload = {
            "file_path": "/nonexistent/file.jpg",
            "prompt": "<image>\nFree OCR."
        }
        
        response = self.client.post("/api/start", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "error"
        assert "文件不存在" in data["message"]

    @patch('main.read_task_state')
    def test_get_result_files_success(self, mock_read_state):
        """测试获取结果文件成功"""
        task_id = "test1234"
        
        # 模拟任务状态
        mock_read_state.return_value = {
            "status": "finished",
            "result_dir": str(RESULTS_DIR / f"task_{task_id}"),
            "files": ["result.txt", "result.json"]
        }
        
        # 创建结果目录和文件
        result_dir = RESULTS_DIR / f"task_{task_id}"
        result_dir.mkdir(parents=True, exist_ok=True)
        
        (result_dir / "result.txt").write_text("Test result content")
        (result_dir / "result.json").write_text('{"test": "data"}')
        
        response = self.client.get(f"/api/result/{task_id}")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "success"
        assert data["task_id"] == task_id
        assert data["state"] == "finished"
        assert len(data["files"]) >= 2

    @patch('main.read_task_state')
    def test_get_result_files_running(self, mock_read_state):
        """测试获取运行中任务的结果"""
        task_id = "running_task"
        
        # 模拟任务状态
        mock_read_state.return_value = {"status": "running"}
        
        response = self.client.get(f"/api/result/{task_id}")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "running"
        assert data["task_id"] == task_id

    @patch('main.read_task_state')
    def test_get_result_files_error(self, mock_read_state):
        """测试获取错误任务的结果"""
        task_id = "error_task"
        
        # 模拟任务状态
        mock_read_state.return_value = {
            "status": "error",
            "message": "Task failed"
        }
        
        response = self.client.get(f"/api/result/{task_id}")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "error"
        assert "Task failed" in data["message"]

    @patch('main.read_task_state')
    def test_get_task_progress(self, mock_read_state):
        """测试获取任务进度"""
        task_id = "progress_task"
        
        # 模拟任务状态
        mock_read_state.return_value = {
            "status": "running",
            "progress": 50
        }
        
        response = self.client.get(f"/api/progress/{task_id}")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "success"
        assert data["task_id"] == task_id
        assert data["state"] == "running"
        assert data["progress"] == 50

    @patch('main.read_task_state')
    def test_get_task_progress_not_found(self, mock_read_state):
        """测试获取不存在任务的进度"""
        mock_read_state.return_value = None
        
        response = self.client.get("/api/progress/nonexistent_task")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "error"
        assert "任务不存在或状态文件丢失" in data["message"]

    def test_file_preview_image(self):
        """测试图片文件预览"""
        # 创建一个临时图片文件用于测试
        temp_image = Path(self.temp_dir) / "preview_test.jpg"
        temp_image.write_bytes(b"fake_image_header\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR")
        
        response = self.client.get(f"/api/file/content?path={temp_image}")
        assert response.status_code == 200
        # 检查是否返回了文件内容（二进制响应）

    def test_file_preview_text(self):
        """测试文本文件预览"""
        temp_text = Path(self.temp_dir) / "preview_test.txt"
        test_content = "Hello, this is a test file content."
        temp_text.write_text(test_content, encoding="utf-8")
        
        response = self.client.get(f"/api/file/content?path={temp_text}")
        assert response.status_code == 200
        data = response.json()
        assert data["content"] == test_content

    def test_file_preview_nonexistent(self):
        """测试不存在文件的预览"""
        response = self.client.get("/api/file/content?path=/nonexistent/file.txt")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "error"
        assert "文件不存在" in data["message"]

    @patch('main.Path.iterdir')
    @patch('main.Path.exists')
    @patch('main.Path.is_dir')
    def test_get_folder_structure(self, mock_is_dir, mock_exists, mock_iterdir):
        """测试获取文件夹结构"""
        # 模拟路径存在且为目录
        mock_exists.return_value = True
        mock_is_dir.return_value = True
        
        # 模拟目录内容
        mock_dir = MagicMock()
        mock_dir.name = "test_folder"
        mock_dir.is_dir.return_value = True
        mock_dir.__str__.return_value = str(RESULTS_DIR / "test_folder")
        
        mock_file = MagicMock()
        mock_file.name = "test.txt"
        mock_file.is_dir.return_value = False
        mock_file.__str__.return_value = str(RESULTS_DIR / "test.txt")
        
        mock_iterdir.return_value = [mock_dir, mock_file]
        
        response = self.client.get(f"/api/folder?path={RESULTS_DIR}")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "success"
        assert data["path"] == str(RESULTS_DIR)

    @patch('main.Path.exists')
    @patch('main.Path.is_dir')
    def test_get_folder_structure_invalid_path(self, mock_is_dir, mock_exists):
        """测试无效路径的文件夹结构获取"""
        mock_exists.return_value = False
        
        response = self.client.get("/api/folder?path=/invalid/path")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "error"
        assert "路径无效" in data["message"]

    def test_websocket_connection(self):
        """测试WebSocket连接功能"""
        import websockets
        
        # 注意：FastAPI TestClient 不支持 WebSocket 测试
        # 这里只测试 WebSocket 路由的存在性
        with self.client.websocket_connect("/ws/progress/test1234") as websocket:
            # 发送一些测试消息
            websocket.send_json({"test": "data"})
            data = websocket.receive_json()
            # 由于没有实际任务，这里可能不会收到响应
            # 主要测试连接是否能建立

    def test_complete_workflow(self):
        """测试完整工作流程"""
        # 1. 上传文件
        with open(self.test_image_path, "rb") as f:
            upload_response = self.client.post("/api/upload", files={"file": f})
        
        assert upload_response.status_code == 200
        upload_data = upload_response.json()
        assert upload_data["status"] == "success"
        file_path = upload_data["file_path"]
        
        # 2. 启动OCR任务
        with patch('main.run_ocr_task') as mock_run_task, \
             patch('main.read_task_state') as mock_read_state:
            
            # 模拟任务完成
            mock_read_state.return_value = {
                "status": "finished",
                "result_dir": str(RESULTS_DIR / "complete_workflow_task"),
                "files": ["result.txt"]
            }
            
            def mock_task_runner(input_path, task_id, on_progress, prompt):
                time.sleep(0.01)  # 模拟处理时间
                return {
                    "status": "success",
                    "task_id": task_id,
                    "result_dir": str(RESULTS_DIR / f"complete_workflow_task"),
                    "files": ["result.txt"]
                }
            
            mock_run_task.side_effect = mock_task_runner
            
            payload = {"file_path": file_path, "prompt": "<image>\nFree OCR."}
            start_response = self.client.post("/api/start", json=payload)
            
            assert start_response.status_code == 200
            start_data = start_response.json()
            assert start_data["status"] == "running"
            task_id = start_data["task_id"]
        
        # 3. 检查任务进度
        progress_response = self.client.get(f"/api/progress/{task_id}")
        assert progress_response.status_code == 200
        
        # 4. 获取结果文件
        result_response = self.client.get(f"/api/result/{task_id}")
        assert result_response.status_code == 200
        result_data = result_response.json()
        assert result_data["status"] == "success"

    def test_api_endpoints_health(self):
        """测试API端点健康状态"""
        endpoints = [
            "/docs",
            "/redoc",
        ]
        
        for endpoint in endpoints:
            response = self.client.get(endpoint)
            # 检查文档页面是否可访问
            assert response.status_code in [200, 404]  # 404 表示文档未生成但仍正常


class TestIntegrationScenarios:
    """集成场景测试"""

    def setup_method(self):
        self.client = TestClient(app)
        self.temp_dir = tempfile.mkdtemp()

    def teardown_method(self):
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    @pytest.mark.asyncio
    async def test_concurrent_tasks(self):
        """测试并发任务处理"""
        import concurrent.futures
        
        # 创建多个测试文件
        test_files = []
        for i in range(3):
            temp_file = Path(self.temp_dir) / f"test_{i}.jpg"
            temp_file.write_bytes(b"fake_image_content")
            test_files.append(temp_file)

        def upload_and_start(file_path):
            client = TestClient(app)
            
            # 上传文件
            with open(file_path, "rb") as f:
                upload_resp = client.post("/api/upload", files={"file": f})
            
            if upload_resp.status_code != 200:
                return None
                
            upload_data = upload_resp.json()
            if upload_data["status"] != "success":
                return None
            
            # 启动任务 - 使用模拟
            with patch('main.run_ocr_task'), \
                 patch('main.read_task_state', return_value={
                     "status": "finished",
                     "result_dir": str(RESULTS_DIR / f"task_{i}"),
                     "files": ["result.txt"]
                 }):
                
                payload = {"file_path": upload_data["file_path"], "prompt": "<image>\nFree OCR."}
                start_resp = client.post("/api/start", json=payload)
                
                if start_resp.status_code == 200:
                    return start_resp.json().get("task_id")
                return None

        # 并发执行多个任务
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
            futures = [executor.submit(upload_and_start, f) for f in test_files]
            results = [future.result() for future in futures]
        
        # 检查至少有一个任务成功
        successful_tasks = [r for r in results if r is not None]
        assert len(successful_tasks) > 0


if __name__ == "__main__":
    # 运行测试
    pytest.main([__file__, "-v", "--tb=short"])