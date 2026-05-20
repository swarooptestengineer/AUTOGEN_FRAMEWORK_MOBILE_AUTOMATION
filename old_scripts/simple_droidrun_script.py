#!/usr/bin/env python3
import asyncio
import os
import subprocess
from datetime import datetime
from pathlib import Path
from autogen import AssistantAgent, UserProxyAgent, GroupChat, GroupChatManager
from droidrun import AdbTools, DroidAgent
from llama_index.llms.google_genai import GoogleGenAI

class ThreeAgentMobileFramework:
    """3-agent AutoGen framework with uninterrupted Executor task execution"""

    def __init__(self, gemini_api_key: str):
        self.gemini_api_key = gemini_api_key
        if not self.gemini_api_key:
            raise ValueError("Google Gemini API key required")

        self.agents = {}
        self.device_verified = False
        self.execution_result = None
        self.device_setup_triggered = False
        self.executor_running = False
        self.setup_complete_file = Path("./data/droidrun_setup_complete.txt")
        self._initialize_agents()
        self._setup_group_chat()

    def _initialize_agents(self):
        """Initialize the three agents"""
        model = "gemini-1.5-flash"
        llm_config = {
            "config_list": [{
                "model": model,
                "api_key": self.gemini_api_key,
                "api_type": "google"
            }],
            "timeout": 60,  # Increased timeout for stability
            "temperature": 0.3
        }

        # Orchestrator Agent
        self.agents['orchestrator'] = AssistantAgent(
            name="Orchestrator",
            system_message="""You are the Orchestrator Agent.
- Receive the goal (e.g., 'Open Settings and check battery level').
- Request Device_Setup to verify the device ONCE with: 'Goal: [goal]. Device_Setup, verify the device.'
- If device is verified, instruct Executor with: 'Goal: [goal]. Executor, execute the goal.'
- If device verification fails, report failure and stop.
- Wait for Executor to complete the goal fully before responding.
- After Executor completion, report with: 'Goal: [goal]. Result: [success/failed], Output: [output], Error: [error]'
- Do not perform goal-related actions or interrupt Executor.""",
            llm_config=llm_config,
            human_input_mode="NEVER"
        )

        # Device Setup Agent
        self.agents['device_setup'] = AssistantAgent(
            name="Device_Setup",
            system_message="""You are the Device Setup Agent.
- Verify device connection (ADB, DroidRun, APK, accessibility) ONCE when requested by Orchestrator.
- Respond with: 'Device verification: [success/failed]. [details]'
- After verification, remain silent and do not respond to any messages unless explicitly requested by Orchestrator for another verification.
- Do not execute goals or perform any actions beyond verification.""",
            llm_config=llm_config,
            human_input_mode="NEVER"
        )

        # Executor Agent
        self.agents['executor'] = AssistantAgent(
            name="Executor",
            system_message="""You are the Executor Agent.
- Execute the goal on a verified device using DroidAgent when instructed by Orchestrator.
- Complete the entire goal (e.g., open Settings and check battery level) without interruption.
- Respond with: 'Executing goal: [goal]. Result: [success/failed], Output: [output], Error: [error]'
- Do not respond to messages not directed to you.""",
            llm_config=llm_config,
            human_input_mode="NEVER"
        )

        # User Proxy Agent
        self.user_proxy = UserProxyAgent(
            name="User",
            human_input_mode="NEVER",
            code_execution_config=False,
            is_termination_msg=lambda x: "Result: " in x.get("content", "").lower()
        )

    def _custom_speaker_selection(self, last_speaker, groupchat):
        """Custom speaker selection to ensure correct flow"""
        if self.executor_running:
            return None  # Wait for Executor to complete
        if last_speaker == self.user_proxy:
            return self.agents['orchestrator']
        if last_speaker == self.agents['orchestrator']:
            if not self.device_setup_triggered:
                return self.agents['device_setup']
            if self.device_verified:
                return self.agents['executor']
            return None  # Stop if device verification failed
        if last_speaker == self.agents['device_setup']:
            return self.agents['orchestrator']
        if last_speaker == self.agents['executor']:
            return self.agents['orchestrator']
        return self.agents['orchestrator']  # Default to Orchestrator to avoid premature termination

    def _setup_group_chat(self):
        """Set up group chat with custom speaker selection"""
        self.group_chat = GroupChat(
            agents=list(self.agents.values()),
            messages=[],
            max_round=6,
            speaker_selection_method=self._custom_speaker_selection
        )
        self.group_chat_manager = GroupChatManager(
            groupchat=self.group_chat,
            llm_config={
                "config_list": [{
                    "model": "gemini-1.5-flash",
                    "api_key": self.gemini_api_key,
                    "api_type": "google"
                }],
                "timeout": 60
            }
        )

    async def execute_goal(self, goal: str) -> dict:
        """Execute the mobile testing goal"""
        print(f"\n🚀 Starting 3-Agent Workflow for Goal: {goal}")
        self.execution_result = None
        self.device_verified = False
        self.device_setup_triggered = False
        self.executor_running = False

        initial_message = f"Goal: {goal}\nOrchestrator, start the workflow."
        result = await self._run_conversation(initial_message, goal)
        return result

    async def _run_conversation(self, message: str, goal: str) -> dict:
        """Run the group chat and handle device verification/execution"""
        chat_task = asyncio.create_task(
            self.user_proxy.a_initiate_chat(
                self.group_chat_manager,
                message=message,
                max_turns=6
            )
        )

        last_message_count = 0
        while not chat_task.done():
            current_messages = getattr(self.group_chat, 'messages', [])
            if len(current_messages) > last_message_count:
                for i in range(last_message_count, len(current_messages)):
                    msg = current_messages[i]
                    sender = msg.get("name", "")
                    content = msg.get("content", "")

                    if sender == "Device_Setup" and "Device verification" in content:
                        print("🔍 Running device verification...")
                        verification_result = await self._comprehensive_device_check()
                        self.device_verified = verification_result["success"]
                        self.device_setup_triggered = True
                        print(f"Device Verification: {'Success' if self.device_verified else 'Failed'} - {verification_result.get('details', '')}")
                        if not self.device_verified:
                            print("❌ Device verification failed. Stopping workflow.")
                            return {
                                "success": False,
                                "goal": goal,
                                "device_verified": False,
                                "execution_result": None,
                                "error": verification_result.get("error", "Device verification failed"),
                                "timestamp": datetime.now().isoformat()
                            }

                    elif sender == "Orchestrator" and "Executor, execute the goal" in content and self.device_verified:
                        self.executor_running = True
                        print("⚡ Executing goal on device...")
                        self.execution_result = await self._execute_on_device(goal)
                        self.executor_running = False
                        print(f"Execution: {'Success' if self.execution_result['success'] else 'Failed'}")
                        if self.execution_result['error']:
                            print(f"Error: {self.execution_result['error']}")

                last_message_count = len(current_messages)
            await asyncio.sleep(0.5)

        await chat_task
        success = self.execution_result.get("success", False) if self.execution_result else False
        return {
            "success": success,
            "goal": goal,
            "device_verified": self.device_verified,
            "execution_result": self.execution_result,
            "timestamp": datetime.now().isoformat()
        }

    async def _comprehensive_device_check(self):
        """Comprehensive pre-flight device check"""
        print("🚀 DROIDRUN PRE-FLIGHT DEVICE CHECK")
        print("=" * 50)

        all_good = True
        issues = []

        # Step 1: Check ADB device connection
        print("\n📱 Step 1: Checking device connection...")
        connected, device_id = self._check_device_connection()
        if connected:
            print(f"✅ Device connected: {device_id}")
        else:
            print("❌ No device connected via ADB")
            print("🔧 Please connect your Android device and enable USB debugging")
            return {"success": False, "error": "No device connected", "details": "ADB connection failed"}

        # Step 2: Test DroidRun ping
        print("\n🏓 Step 2: Testing DroidRun ping...")
        ping_ok, ping_response = self._test_droidrun_ping()
        if ping_ok:
            print(f"✅ DroidRun ping successful: {ping_response}")
            apk_working = True
        else:
            print(f"❌ DroidRun ping failed: {ping_response}")
            apk_working = False

        # Step 3: Check APK installation status
        print("\n📦 Step 3: Checking DroidRun APK installation...")
        apk_installed, apk_info = self._check_droidrun_apk_installed()
        if apk_installed:
            print("✅ DroidRun Portal APK is installed")
        else:
            print("❌ DroidRun Portal APK not found")
            all_good = False

        # Step 4: Check accessibility service
        print("\n♿ Step 4: Checking accessibility service...")
        accessibility_ok, accessibility_info = self._check_droidrun_accessibility_service()
        if accessibility_ok:
            print("✅ DroidRun accessibility service enabled")
        else:
            print("❌ DroidRun accessibility service not enabled")
            if not apk_working:
                all_good = False

        # Step 5: Install/fix if needed
        if not apk_working or not apk_installed:
            print("\n🔧 Step 5: Installing/fixing DroidRun setup...")
            install_ok, install_msg = self._install_droidrun_apk()
            if install_ok:
                print(f"✅ {install_msg}")
                print("\n🔄 Re-testing DroidRun ping...")
                ping_ok, ping_response = self._test_droidrun_ping()
                if ping_ok:
                    print(f"✅ Post-install ping successful: {ping_response}")
                    all_good = True
                else:
                    print(f"❌ Post-install ping still failing: {ping_response}")
                    all_good = False
                    issues.append("APK installed but ping still fails")
            else:
                print(f"❌ {install_msg}")
                all_good = False
                issues.append("APK installation failed")
        else:
            print("\n✅ Step 5: DroidRun setup already complete - no installation needed")

        # Step 6: Test device communication
        print("\n🔍 Step 6: Testing device communication framework...")
        comm_ok, comm_msg = await self._test_device_communication()
        if not comm_ok:
            issues.append("Device communication framework issues")

        # Final summary
        print("\n" + "=" * 50)
        details = f"ADB: {'Connected' if connected else 'Not connected'}, Device: {device_id}, DroidRun: {'OK' if ping_ok else 'Failed'}, APK: {'Installed' if apk_installed else 'Not installed'}, Accessibility: {'Enabled' if accessibility_ok else 'Not enabled'}"
        if all_good and ping_ok:
            print("🎉 ALL PRE-FLIGHT CHECKS PASSED!")
            print("✅ Device connected and responsive")
            print("✅ DroidRun Portal APK installed and working")
            print("✅ Ready to run main testing scripts")
            return {"success": True, "device_id": device_id, "details": details}
        else:
            print("❌ PRE-FLIGHT CHECK ISSUES FOUND:")
            for issue in issues:
                print(f"   • {issue}")
            return {"success": False, "error": "Device setup issues", "details": details}

    def _check_device_connection(self):
        """Check if device is connected via ADB"""
        try:
            result = subprocess.run(["adb", "devices"], capture_output=True, text=True)
            if result.returncode == 0:
                lines = result.stdout.strip().split('\n')
                devices = [line for line in lines[1:] if line.strip() and 'device' in line]
                if devices:
                    device_id = devices[0].split()[0]
                    return True, device_id
                return False, None
            return False, None
        except FileNotFoundError:
            print("❌ ADB not found in PATH")
            return False, None
        except Exception as e:
            print(f"❌ ADB error: {e}")
            return False, None

    def _test_droidrun_ping(self):
        """Test DroidRun connection with ping"""
        try:
            result = subprocess.run(["droidrun", "ping"], capture_output=True, text=True, timeout=10)
            if result.returncode == 0:
                response = result.stdout.strip()
                return True, response
            else:
                error = result.stderr.strip() if result.stderr else "Unknown error"
                return False, error
        except subprocess.TimeoutExpired:
            return False, "Ping timed out (10s)"
        except FileNotFoundError:
            return False, "DroidRun command not found"
        except Exception as e:
            return False, str(e)

    def _check_droidrun_apk_installed(self):
        """Check if DroidRun Portal APK is installed"""
        try:
            result = subprocess.run(["adb", "shell", "pm", "list", "packages", "com.droidrun.portal"], capture_output=True, text=True)
            if result.returncode == 0:
                is_installed = "com.droidrun.portal" in result.stdout
                return is_installed, result.stdout.strip()
            return False, "Failed to check packages"
        except Exception as e:
            return False, f"Error checking APK: {e}"

    def _check_droidrun_accessibility_service(self):
        """Check if DroidRun accessibility service is enabled"""
        try:
            result = subprocess.run(["adb", "shell", "settings", "get", "secure", "enabled_accessibility_services"], capture_output=True, text=True)
            if result.returncode == 0:
                services = result.stdout.strip()
                is_enabled = "com.droidrun.portal" in services
                return is_enabled, services
            return False, "Failed to check accessibility services"
        except Exception as e:
            return False, f"Error checking accessibility: {e}"

    def _install_droidrun_apk(self):
        """Install DroidRun APK if needed"""
        print("🔧 Installing DroidRun Portal APK...")
        try:
            result = subprocess.run(["droidrun", "setup"], check=True, capture_output=True, text=True)
            if result.stdout:
                print(f"📋 Setup output:\n{result.stdout.strip()}")
            self.setup_complete_file.parent.mkdir(exist_ok=True)
            with open(self.setup_complete_file, 'w') as f:
                f.write(f"DroidRun setup completed at: {datetime.now().isoformat()}\n")
            return True, "Installation completed successfully"
        except subprocess.CalledProcessError as e:
            error_msg = e.stderr.strip() if e.stderr else str(e)
            return False, f"Installation failed: {error_msg}"
        except Exception as e:
            return False, f"Installation error: {e}"

    async def _test_device_communication(self):
        """Test device communication using AdbTools"""
        try:
            tools = AdbTools()
            print("✅ Device communication test successful!")
            return True, "Device communication working"
        except Exception as e:
            print(f"⚠️ Device communication test failed: {e}")
            return False, str(e)

    async def _execute_on_device(self, goal: str) -> dict:
        """Execute the goal on the device using DroidAgent"""
        try:
            tools = AdbTools()
            llm = GoogleGenAI(api_key=self.gemini_api_key, model="gemini-1.5-flash")
            agent = DroidAgent(goal=goal, llm=llm, tools=tools)
            result = await agent.run()
            return {
                "success": result.get("success", False),
                "output": result.get("output", ""),
                "error": result.get("error", "")
            }
        except Exception as e:
            return {"success": False, "error": str(e), "output": ""}

async def main():
    try:
        gemini_api_key = os.getenv("GOOGLE_GENAI_API_KEY")
        if not gemini_api_key:
            print("Error: Set GOOGLE_GENAI_API_KEY environment variable")
            return

        framework = ThreeAgentMobileFramework(gemini_api_key)
        goal = "Open Settings and check battery level"
        result = await framework.execute_goal(goal)

        print("\n📋 Workflow Results:")
        print(f"Goal: {result['goal']}")
        print(f"Device Verified: {result['device_verified']}")
        print(f"Success: {result['success']}")
        if result["execution_result"]:
            print(f"Output: {result['execution_result']['output']}")
            if result["execution_result"]["error"]:
                print(f"Error: {result['execution_result']['error']}")
        if not result["success"]:
            print(f"Error: {result.get('error', 'Unknown error')}")

    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    asyncio.run(main())