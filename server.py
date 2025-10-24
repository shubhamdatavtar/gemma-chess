from http.server import HTTPServer, BaseHTTPRequestHandler
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import json
import os
import threading

# Global variables for model and tokenizer
model = None
tokenizer = None
model_loaded = False
loading_in_progress = False

def load_model():
    global model, tokenizer, model_loaded, loading_in_progress
    
    if model_loaded or loading_in_progress:
        return
    
    loading_in_progress = True
    model_name = "shubhamdatavtar/gemma-chess"
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    print("Loading model...")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map="cpu",
        low_cpu_mem_usage=True
    )
    model_loaded = True
    loading_in_progress = False
    print("Model loaded successfully!")

class RequestHandler(BaseHTTPRequestHandler):
    
    def do_GET(self):
        if self.path == '/':
            self.send_response(200)
            self.send_header('Content-type', 'application/json')
            self.end_headers()
            response = {
                "status": "running",
                "model": "shubhamdatavtar/gemma-chess",
                "model_loaded": model_loaded,
                "endpoints": {
                    "/generate": "POST - Generate chess advice",
                    "/health": "GET - Health check"
                }
            }
            self.wfile.write(json.dumps(response).encode())
        
        elif self.path == '/health':
            self.send_response(200)
            self.send_header('Content-type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps({"status": "healthy", "model_loaded": model_loaded}).encode())
        
        else:
            self.send_response(404)
            self.end_headers()
    
    def do_POST(self):
        if self.path == '/generate':
            try:
                # Load model on first request if not loaded
                if not model_loaded:
                    if not loading_in_progress:
                        print("First request - loading model in background...")
                        # Load model in the current thread (blocking)
                        load_model()
                    else:
                        self.send_response(503)
                        self.send_header('Content-type', 'application/json')
                        self.end_headers()
                        self.wfile.write(json.dumps({"error": "Model is still loading, please try again in a moment"}).encode())
                        return
                
                content_length = int(self.headers['Content-Length'])
                post_data = self.rfile.read(content_length)
                data = json.loads(post_data.decode())
                
                prompt = data.get('prompt', '')
                max_tokens = data.get('max_tokens', 200)
                temperature = data.get('temperature', 0.7)
                
                if not prompt:
                    self.send_response(400)
                    self.send_header('Content-type', 'application/json')
                    self.end_headers()
                    self.wfile.write(json.dumps({"error": "No prompt provided"}).encode())
                    return
                
                # Generate response
                inputs = tokenizer(prompt, return_tensors="pt")
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=max_tokens,
                    temperature=temperature,
                    do_sample=True,
                    top_p=0.9
                )
                
                response_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
                
                self.send_response(200)
                self.send_header('Content-type', 'application/json')
                self.end_headers()
                
                response = {
                    "prompt": prompt,
                    "response": response_text,
                    "model": "shubhamdatavtar/gemma-chess"
                }
                self.wfile.write(json.dumps(response).encode())
            
            except Exception as e:
                self.send_response(500)
                self.send_header('Content-type', 'application/json')
                self.end_headers()
                self.wfile.write(json.dumps({"error": str(e)}).encode())
        else:
            self.send_response(404)
            self.end_headers()
    
    def log_message(self, format, *args):
        # Custom logging
        print(f"{self.address_string()} - {format % args}")

def run_server():
    port = int(os.environ.get('PORT', 8080))
    
    # Start server IMMEDIATELY - don't load model yet
    print(f"Starting server on port {port}...")
    print("Model will be loaded on first request")
    
    server = HTTPServer(('0.0.0.0', port), RequestHandler)
    print(f"Server ready and listening on port {port}")
    server.serve_forever()

if __name__ == '__main__':
    run_server()