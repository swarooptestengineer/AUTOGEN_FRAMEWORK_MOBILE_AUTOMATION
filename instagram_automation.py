#!/usr/bin/env python3
import asyncio
from droidrun import AdbTools, DroidAgent
from llama_index.llms.google_genai import GoogleGenAI


async def main():
    # Load tools
    tools = AdbTools()
    # set up google gemini llm
    llm = GoogleGenAI(
        api_key="AIzaSyDsa4pYJeRvyZLw0gneKFkmyu2uaXJphiw",  # Replace with your Gemini API key
        model="gemini-1.5-flash",  # or "gemini-2.5-pro" for enhanced reasoning
    )

    # Create agent
    agent = DroidAgent(
        goal="""Open Instagram app, wait for it to load completely, then navigate to the reels section.
Once reels section open, 
1. FIRST: Look at the current reel and tap the share button (arrow icon) on the right side
2. Wait for share menu to open
3. Find and tap 'Copy link' or 'Copy URL' option 
4. Wait for "Link copied" confirmation message
5. IMPORTANT: Print/output the copied reel URL immediately 
6. Tap outside the share menu or press back to close it
7. ONLY THEN: Swipe up to go to next reel
8. Wait 2 seconds for next reel to load
9. Repeat steps 1-8 for the next reel.""",
        llm=llm,
        tools=tools
    )

    # Run agent
    result = await agent.run()
    print(f"Success: {result['success']}")
    if result.get('output'):
        print(f"Output: {result['output']}")


if __name__ == "__main__":
    asyncio.run(main())