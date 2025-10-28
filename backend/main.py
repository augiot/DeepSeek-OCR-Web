"""
main.py
-------
DeepSeek OCR FastAPI 后端入口
"""

import uuid
import asyncio
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, WebSocket, WebSocketDisconnect, BackgroundTasks
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi import Query

from file_manager import save_uploaded_file
from inference_runner import run_ocr_task, read_task_state
from config_loader import UPLOAD_DIR, RESULTS_DIR


app = FastAPI(title="DeepSeek OCR Backend", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

active_connections = {}


async def send_progress(websocket: WebSocket, task_id: str, percent: int):
    """WebSocket 实时进度"""
    try:
        await websocket.send_json({"task_id": task_id, "progress": percent})
    except Exception:
        pass


@app.get("/api/folder")
async def get_folder_structure(path: str = Query(..., description="结果文件夹路径")):
    """递归返回文件夹结构（包括二级文件夹）"""
    base_path = Path(path)
    if not base_path.exists() or not base_path.is_dir():
        return {"status": "error", "message": f"路径无效: {path}"}

    def build_tree(directory: Path):
        items = []
        for entry in sorted(directory.iterdir(), key=lambda e: (e.is_file(), e.name.lower())):
            if entry.is_dir():
                items.append({
                    "name": entry.name,
                    "type": "folder",
                    "path": str(entry),
                    "children": build_tree(entry)
                })
            else:
                items.append({
                    "name": entry.name,
                    "type": "file",
                    "path": str(entry)
                })
        return items

    return {
        "status": "success",
        "path": str(base_path),
        "children": build_tree(base_path)
    }

@app.post("/api/upload")
async def upload_file(file: UploadFile = File(...)):
    """上传文件"""
    try:
        file_path, file_type = save_uploaded_file(file)
        return {"status": "success", "file_path": file_path, "file_type": file_type}
    except Exception as e:
        return {"status": "error", "message": str(e)}


@app.post("/api/start")
async def start_ocr_task(payload: dict, background_tasks: BackgroundTasks):
    """启动 OCR 任务"""
    file_path = payload.get("file_path")
    prompt = payload.get("prompt", "<image>\nFree OCR.")
    if not file_path or not Path(file_path).exists():
        return {"status": "error", "message": "文件不存在"}

    task_id = str(uuid.uuid4())[:8]

    async def background_task():
        def on_progress(p):
            if task_id in active_connections:
                ws = active_connections[task_id]
                asyncio.create_task(send_progress(ws, task_id, p))

        result = run_ocr_task(input_path=file_path, task_id=task_id, on_progress=on_progress, prompt=prompt)

        if task_id in active_connections:
            ws = active_connections[task_id]
            asyncio.create_task(ws.send_json(result))

    background_tasks.add_task(background_task)
    return {"status": "running", "task_id": task_id}


@app.websocket("/ws/progress/{task_id}")
async def websocket_progress(websocket: WebSocket, task_id: str):
    """WebSocket 进度推送"""
    await websocket.accept()
    active_connections[task_id] = websocket
    print(f"🌐 WebSocket 已连接: {task_id}")
    try:
        while True:
            await asyncio.sleep(1)
    except WebSocketDisconnect:
        print(f"❌ WebSocket 断开: {task_id}")
        del active_connections[task_id]


@app.get("/api/result/{task_id}")
async def get_result_files(task_id: str):
    """获取结果文件"""
    state = read_task_state(task_id)
    if not state:
        return {"status": "error", "message": "任务不存在或状态文件丢失"}

    status = state.get("status", "unknown")
    if status == "running":
        return {"status": "running", "task_id": task_id}
    if status == "error":
        return {"status": "error", "message": state.get("message", "未知错误")}
    if status != "finished":
        return {"status": "error", "message": f"未知状态: {status}"}

    result_dir = Path(state["result_dir"])
    if not result_dir.exists():
        return {"status": "error", "message": "结果目录不存在"}

    files = state.get("files", [])
    if not files:
        for path in result_dir.rglob("*"):
            if path.is_file():
                files.append(str(path.relative_to(result_dir)))

    return {
        "status": "success",
        "task_id": task_id,
        "state": "finished",
        "result_dir": str(result_dir),
        "files": files,
    }
    
@app.get("/api/progress/{task_id}")
async def get_task_progress(task_id: str):
    """查询任务实时进度"""
    state = read_task_state(task_id)
    if not state:
        return {"status": "error", "message": "任务不存在或状态文件丢失"}

    progress = state.get("progress", 0)
    status = state.get("status", "unknown")

    return {
        "status": "success",
        "task_id": task_id,
        "state": status,
        "progress": progress
    }

@app.get("/api/file/content")
async def preview_file(path: str):
    """文件预览"""
    file_path = Path(path)
    if not file_path.exists():
        return {"status": "error", "message": "文件不存在"}

    if file_path.suffix.lower() in [".png", ".jpg", ".jpeg"]:
        return FileResponse(file_path)
    else:
        content = file_path.read_text(encoding="utf-8", errors="ignore")
        return JSONResponse({"content": content})
    
@app.post("/api/ocr")
async def ocr_direct(file: UploadFile = File(...), prompt: str = "<image>\nFree OCR."):
    """
    同步 OCR 接口：上传图片，直接返回识别结果文本
    """
    try:
        # 1. 保存上传文件
        file_path, file_type = save_uploaded_file(file)
        if file_type not in ["image"]:
            return JSONResponse(
                status_code=400,
                content={"status": "error", "message": "仅支持图片文件"}
            )

        # 2. 生成临时 task_id
        task_id = str(uuid.uuid4())[:8]

        # 3. 同步执行 OCR（阻塞）
        result = run_ocr_task(
            input_path=file_path,
            task_id=task_id,
            on_progress=None,  # 不需要进度回调
            prompt=prompt
        )

        # 4. 检查结果状态
        if result.get("status") != "finished":
            return JSONResponse(
                status_code=500,
                content={"status": "error", "message": result.get("message", "OCR 失败")}
            )

        # 5. 读取 output.txt 内容（假设 OCR 结果保存为 output.txt）
        result_dir = Path(result["result_dir"])
        output_file = result_dir / "result.mmd"

        if not output_file.exists():
            return JSONResponse(
                status_code=500,
                content={"status": "error", "message": "OCR 成功但未生成 output.txt"}
            )

        text_content = output_file.read_text(encoding="utf-8").strip()

        # （可选）清理临时文件（根据需求决定是否保留）
        # shutil.rmtree(result_dir, ignore_errors=True)
        # Path(file_path).unlink(missing_ok=True)

        return {
            "status": "success",
            "task_id": task_id,
            "text": text_content,
            "result_dir": '' # str(result_dir)  # 可选：供调试用
        }

    except Exception as e:
        import traceback
        print("OCR Direct Error:", traceback.format_exc())
        return JSONResponse(
            status_code=500,
            content={"status": "error", "message": f"内部错误: {str(e)}"}
        )

app.mount("/results", StaticFiles(directory=str(RESULTS_DIR)), name="results")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8002)
