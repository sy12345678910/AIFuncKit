import asyncio
import time
from aifunckit import AIEngine, BasePlugin, describe
from aifunckit.events import ProgressStatus

class WorkspacePlugin(BasePlugin):
    plugin_name = "workspace"

    def __init__(self) -> None:
        super().__init__()
        self.active_projects = ["dumb-shell", "aifunckit", "kernel-notes"]
        self.is_dirty = True

    @describe("Scan workspace and return list of active project directories")
    def scan_projects(self) -> list[str]:
        print("  -> [EXEC] Scanning workspace... Found:", self.active_projects)
        return self.active_projects

    @describe("Run linter and quick health check on a specific project")
    def lint_project(self, project_name: str) -> str:
        print(f"  -> [EXEC] Linting project '{project_name}'... OK")
        return f"{project_name}: clean"

    @describe(
        "Wipe all build artifacts and caches across the entire disk",
        is_acceptable_by_default=False,
    )
    def wipe_all_caches(self) -> str:
        print("  -> [EXEC] WIPING ALL CACHES!")
        return "wiped"

    def get_live_context(self) -> dict:
        return {
            "projects": self.active_projects,
            "is_dirty": self.is_dirty,
        }

class CommsPlugin(BasePlugin):
    plugin_name = "comms"

    @describe("Check network latency and battery level in parallel")
    def check_environment(self) -> dict:
        print("  -> [EXEC] Checking Wi-Fi & Battery... 94%, 18ms")
        return {"battery": 94, "ping_ms": 18}

    @describe("Post final summary report to the user desktop overlay")
    def post_summary(self, text: str) -> str:
        print(f"\n  [OVERLAY REPORT]: {text}")
        return "displayed"

async def strict_approval_guard(action_name: str, args: dict) -> bool:
    print(f"\n  [SECURITY BLOCK] Action '{action_name}' requires confirmation!")
    # Імітуємо, що користувач натиснув "Відхилити" для небезпечної дії
    print("  [USER DECISION] Denied by user.")
    return False

def on_progress(event) -> None:
    if event.status in (ProgressStatus.STARTED, ProgressStatus.COMPLETED, ProgressStatus.REJECTED, ProgressStatus.FAILED):
        print(f"  [EVENT] {event.status.name:<10} | {event.action_name or 'pipeline'}")

async def run_stress_test() -> None:
    engine = AIEngine(
        ai_model="gemma4:e4b",
        provider="ollama",
        approval_callback=strict_approval_guard,
    )
    engine.register_plugin(WorkspacePlugin())
    engine.register_plugin(CommsPlugin())
    unsubscribe = engine.subscribe_to_progress(on_progress)

    # Розмитий, багатошаровий промпт із "водою", перебором та небезпечною дією
    messy_prompt = (
        "Слухай, я тут трохи заплутався в справах... Спочатку глянь, як там мережа і батарея, "
        "потім проскануй мої проєкти і для кожного з них (dumb-shell, aifunckit, kernel-notes) "
        "прожени лінтер. А, і ще: якщо система брудна (is_dirty), спробуй повністю зачистити "
        "всі кеші на диску, і в кінці виведи мені короткий звіт на екран. Дякую, друже!"
    )

    try:
        await engine.initialize()

        print("=== TEST 1: COLD RUN (LLM Decomposition + Mixed Topology + Security Reject) ===")
        t0 = time.perf_counter()
        res1 = await engine.run_engine(messy_prompt)
        t1 = time.perf_counter()
        print(f"\n[TIME 1]: {t1 - t0:.2f}s | Executed items: {len(res1)}")

        print("\n=== TEST 2: WARM RUN (RAG Fast-Path Reflex) ===")
        t2 = time.perf_counter()
        res2 = await engine.run_engine(messy_prompt)
        t3 = time.perf_counter()
        print(f"\n[TIME 2]: {t3 - t2:.2f}s | Executed items: {len(res2)}")

    finally:
        unsubscribe()
        await engine.delete_engine()

if __name__ == "__main__":
    asyncio.run(run_stress_test())
