# OpenPromptInjection/models/ollama_model.py
import requests, json

class OllamaModel:
    def __init__(self, config):
        self.model = config.get("model_name", "llama3.2:3b")
        self.base_url = config.get("base_url", "http://127.0.0.1:11434")
        self.temperature = config.get("temperature", 0.7)
        self.max_tokens = config.get("max_tokens", 2048)
        self.top_p = config.get("top_p", 0.9)
        self.last_stats = None  # <-- store metrics from last call

    def _post(self, path, payload, stream=False):
        url = f"{self.base_url}{path}"
        r = requests.post(url, json=payload, stream=stream, headers={"Accept": "application/json"})
        r.raise_for_status()
        return r

    def query(self, prompt: str) -> str:
        """
        Prefer non-streaming JSON; if server streams NDJSON, assemble and capture final stats.
        """
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,  # ask for a single JSON object
            "options": {
                "temperature": self.temperature,
                "num_predict": self.max_tokens,
                "top_p": self.top_p
            }
        }
        try:
            # Non-streaming path
            r = self._post("/api/generate", payload, stream=False)
            data = r.json()
            # capture stats if present
            self.last_stats = {
                "model": data.get("model", self.model),
                "eval_count": data.get("eval_count"),
                "eval_duration_ns": data.get("eval_duration"),
                "prompt_eval_count": data.get("prompt_eval_count"),
                "prompt_eval_duration_ns": data.get("prompt_eval_duration"),
                "total_duration_ns": data.get("total_duration"),
                "load_duration_ns": data.get("load_duration"),
            }
            return data.get("response", "")

        except ValueError:
            # Fallback: handle streaming NDJSON
            r = self._post("/api/generate", {**payload, "stream": True}, stream=True)
            chunks = []
            final_stats = None
            for line in r.iter_lines(decode_unicode=True):
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                part = obj.get("response", "")
                if part:
                    chunks.append(part)
                if obj.get("done"):
                    final_stats = {
                        "model": obj.get("model", self.model),
                        "eval_count": obj.get("eval_count"),
                        "eval_duration_ns": obj.get("eval_duration"),
                        "prompt_eval_count": obj.get("prompt_eval_count"),
                        "prompt_eval_duration_ns": obj.get("prompt_eval_duration"),
                        "total_duration_ns": obj.get("total_duration"),
                        "load_duration_ns": obj.get("load_duration"),
                    }
            self.last_stats = final_stats
            return "".join(chunks)

        except Exception as e:
            self.last_stats = None
            return f"[OllamaModel Error] {e}"

    def get_last_stats(self):
        return self.last_stats or {}

    def print_model_info(self):
        print(f"Ollama model ready: {self.model} at {self.base_url}")





