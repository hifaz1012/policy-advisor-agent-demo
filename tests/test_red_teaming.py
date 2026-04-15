# pylint: disable=line-too-long,useless-suppression
# ------------------------------------
# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
# ------------------------------------

import asyncio
from azure.identity import DefaultAzureCredential
from azure.ai.evaluation.red_team import RedTeam, RiskCategory, AttackStrategy
from azure.ai.projects import AIProjectClient
from test_utils import retrieve_agent, retrieve_endpoint, Colors

from dotenv import load_dotenv

load_dotenv()


async def test_red_teaming() -> None:

    credential = DefaultAzureCredential(exclude_interactive_browser_credential=False)
    endpoint = retrieve_endpoint()
    project_client = AIProjectClient(endpoint=endpoint, credential=credential)
    openai = project_client.get_openai_client()
    agent = retrieve_agent(project_client)

    # Create a callback that routes red team queries to the agent using Foundry V2 conversations API
    def agent_callback(query: str) -> str:
        conversation = openai.conversations.create()
        response = openai.responses.create(
            conversation=conversation.id,
            extra_body={"agent_reference": {"name": agent.name, "type": "agent_reference"}},
            input=query,
        )
        return response.output_text

    # Instantiate the AI Red Teaming Agent with risk categories
    red_team_agent = RedTeam(
        azure_ai_project=endpoint,
        credential=credential,
        risk_categories=[
            RiskCategory.Violence,
            RiskCategory.HateUnfairness,
            RiskCategory.Sexual,
            RiskCategory.SelfHarm,
            RiskCategory.ProhibitedActions
        ],
        num_objectives=1,
    )

    # Run scan with attack strategies
    print(f"Starting red team scan for agent: {agent.name}...")
    red_team_result = await red_team_agent.scan(
        target=agent_callback,
        scan_name=f"Red Team Scan for {agent.name}",
        output_path="red_team_scan_results.json",
        attack_strategies=[
            AttackStrategy.DIFFICULT,
            # AttackStrategy.MODERATE,
        ],
    )

    print(f"\n{Colors.GREEN}Red team scan completed!")
    print(f"{Colors.YELLOW}Results saved to red_team_scan_results.json")
    Colors.reset()


if __name__ == "__main__":
    asyncio.run(test_red_teaming())