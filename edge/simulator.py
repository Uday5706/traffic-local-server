import paho.mqtt.client as mqtt
import json
import time
import random
import threading

# You can change this to "test.mosquitto.org" or "broker.hivemq.com" if you don't have local mosquitto installed!
BROKER = "broker.hivemq.com" 
PORT = 1883
TOPICS = {"main": "telemetry/edge", "amb": "v2x/ambulance"}

def on_connect(client, userdata, flags, rc, properties=None):
    if rc == 0:
        print(f"--- TIER 1 EDGE SIMULATOR CONNECTED TO {BROKER} ---")
        print("Pumping live JSON bounding-box telemetry to the Cloud Backend at 1Hz...")
    else:
        print(f"Failed to connect, return code {rc}")

client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
client.on_connect = on_connect

try:
    client.connect(BROKER, PORT, 60)
    client.loop_start()
except Exception as e:
    print(f"Warning: Broker connection failed: {e}. Ensure Mosquitto is running or change BROKER to an online sandbox.")
    exit(1)

def telemetry_loop():
    while True:
        # Simulate Heavy Traffic on North Lane
        north = {"lane": "North", "primary": random.randint(70, 90), "spill": random.randint(0, 10), "exit": 20, "edges": {}}
        # Simulate Low Traffic on South Lane
        south = {"lane": "South", "primary": random.randint(10, 25), "spill": 0, "exit": 20, "edges": {}}
        # Simulate Medium Traffic on East and West
        east = {"lane": "East", "primary": random.randint(30, 50), "spill": 5, "exit": 30, "edges": {}}
        west = {"lane": "West", "primary": random.randint(20, 40), "spill": 0, "exit": 10, "edges": {}}
        
        client.publish(TOPICS["main"], json.dumps(north))
        client.publish(TOPICS["main"], json.dumps(south))
        client.publish(TOPICS["main"], json.dumps(east))
        client.publish(TOPICS["main"], json.dumps(west))
        
        print(f"[EDGE NODE] Pushed Frame | North: {north['primary']}%, South: {south['primary']}%, East: {east['primary']}%, West: {west['primary']}%")
        time.sleep(1) # Emit 1 frame per second to simulate compressed YOLOv8 bandwidth

# Start the continuous loop
try:
    telemetry_loop()
except KeyboardInterrupt:
    print("\nShutting down AI Vision Simulator.")
    client.loop_stop()
    client.disconnect()
