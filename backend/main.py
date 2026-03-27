import asyncio
from fastapi import FastAPI, WebSocket, Request
from fastapi.middleware.cors import CORSMiddleware
from mqtt_handler import start_mqtt_client
from engine import TrafficEngine
from contextlib import asynccontextmanager

engine = TrafficEngine()

LATEST_FRAMES = {}
LATEST_LATENCY = {"yolo_ms": 0, "bev_ms": 0, "engine_ms": 0}

class ConnectionManager:
    def __init__(self):
        self.active_connections: list[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)

    def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)

    async def broadcast(self, message: dict):
        for connection in list(self.active_connections):
            try:
                await connection.send_json(message)
            except Exception:
                self.disconnect(connection)

manager = ConnectionManager()

async def engine_ticker():
    """Background task: ticks the engine state machine every 1 second."""
    while True:
        engine.tick_wait_times()
        await asyncio.sleep(1)

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: Start MQTT + Engine ticker
    mqtt_client = start_mqtt_client(engine)
    ticker_task = asyncio.create_task(engine_ticker())
    yield
    # Shutdown
    ticker_task.cancel()
    mqtt_client.loop_stop()
    mqtt_client.disconnect()

app = FastAPI(title="Northern Blades Core API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/api/telemetry")
async def telemetry(request: Request):
    """Edge camera telemetry ingestion (does NOT reset state)."""
    payload = await request.json()
    engine.ingest_telemetry(payload)
    lane = payload.get("lane")
    if "frame_b64" in payload:
        LATEST_FRAMES[lane] = payload["frame_b64"]
    return {"status": "Telemetry accepted", "lane": lane}

@app.post("/api/override")
async def override_telemetry(request: Request):
    """Manual sandbox override (resets state for testing)."""
    payload = await request.json()
    engine.ingest_sandbox(payload)
    
    # Broadcast the override event to connected clients
    await manager.broadcast({
        "type": "OVERRIDE_EVENT",
        "data": payload
    })
    
    return {"status": "Manual Sandbox Evaluated"}

@app.post("/api/box")
async def box_density(request: Request):
    """5th Camera (God's Eye) box density ingestion."""
    payload = await request.json()
    engine.ingest_box_density(payload)
    return {
        "status": "Box density updated",
        "box_density": engine.box_density,
        "box_camera_ok": engine.box_camera_ok,
    }

@app.get("/api/state")
def get_full_state():
    """Return the complete engine state for dashboards."""
    return engine.get_current_state()

@app.post("/api/latency")
async def latency_telemetry(request: Request):
    """Receive pipeline latency metrics from the edge demo node."""
    global LATEST_LATENCY
    LATEST_LATENCY = await request.json()
    return {"status": "Latency updated"}

@app.get("/")
def read_root():
    return {"status": "Fluid Mass Engine Online", "active_green": engine.get_active_green()}

@app.websocket("/ws/telemetry")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            state = engine.get_current_state()
            state["frames"] = LATEST_FRAMES
            state["latency"] = LATEST_LATENCY
            await websocket.send_json(state)
            await asyncio.sleep(1)
    except Exception as e:
        print("[WS] Client disconnected")

@app.websocket("/ws/events")
async def websocket_events(websocket: WebSocket):
    """Dedicated endpoint for event broadcasting (e.g., overrides)."""
    await manager.connect(websocket)
    try:
        while True:
            # Keep the connection alive and wait for disconnects
            await websocket.receive_text()
    except Exception:
        pass
    finally:
        manager.disconnect(websocket)

