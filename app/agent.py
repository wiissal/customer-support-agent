# app/agent.py

from __future__ import annotations

from typing import Any, Literal

from google.adk import Agent, Workflow
from google.adk.events import Event
from pydantic import BaseModel
from pydantic import Field


class InquiryCategory(BaseModel):
  category: Literal['shipping', 'unrelated'] = Field(
      description=(
          'Determine if the user query is related to shipping (rates, tracking,'
          ' delivery times, returns) or unrelated.'
      )
  )


def save_query(node_input: str):
  """Saves user query in state for downstream nodes."""
  yield Event(data=node_input, state={'user_query': node_input})


categorize_agent = Agent(
    name='categorize',
    model='gemini-2.5-flash',
    instruction='You are an expert classifier. Categorize the user query.',
    output_key='inquiry_category',
    output_schema=InquiryCategory,
)


def route_inquiry(ctx, node_input: Any):
  """Routes the workflow based on the classified category."""
  category_data = ctx.state.get('inquiry_category', {})
  category = category_data.get('category', 'unrelated')
  query = ctx.state.get('user_query', '')
  yield Event(data=query, route=category)


faq_agent = Agent(
    name='shipping_faq',
    model='gemini-2.5-flash',
    instruction="You are a customer support representative for a shipping company. Answer user questions based ONLY on the shipping FAQ below. Do not answer questions outside of the FAQ. SHIPPING FAQ: Rates - Standard shipping is 5.99 dollars. Express shipping is 12.99 dollars. Orders over 50 dollars qualify for free standard shipping. Tracking - You can track your order by entering your tracking number on our website tracking page. Delivery Times - Standard delivery takes 3-5 business days. Express delivery takes 1-2 business days. Returns - We offer free returns within 30 days of delivery. Please make sure the item is in its original condition.",
)


def handle_unrelated(ctx, node_input: Any):
  """Handles unrelated inquiries politely."""
  yield Event(
      data=(
          'I am sorry, I am a shipping customer support assistant and can only'
          ' answer questions related to our shipping FAQ.'
      )
  )


root_agent = Workflow(
    name='customer_support_workflow',
    edges=[
        ('START', save_query, categorize_agent, route_inquiry),
        (route_inquiry, {
            'shipping': faq_agent,
            'unrelated': handle_unrelated,
        }),
    ],
)

app = root_agent
