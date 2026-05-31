"""
Persistence for owner-managed private data (employees, shifts, inventory).

This is data the AI can never know or invent — the owner enters it through the
dashboard. It is stored PER BUSINESS in a subdirectory next to the scraped
ScoutProfile so the two never collide:

    marquee/data/businesses/<business_id>.json          <- scraped profile (business_store.py)
    marquee/data/businesses/<business_id>/employees.json <- owner data (this module)
    marquee/data/businesses/<business_id>/shifts.json
    marquee/data/businesses/<business_id>/inventory.json

`business_store.list_profiles()` only reads top-level ``*.json`` files, so the
per-business subdirectory is invisible to it. This is a thin, dependency-free
filesystem wrapper; the directory is created on demand. Every loader returns an
empty list when nothing is saved yet, so callers never special-case "no data".
"""

from __future__ import annotations

import json
import os
from typing import Type, TypeVar

from pydantic import BaseModel

from marquee.models import Employee, InventoryRecord, Shift

_STORE_DIR = os.path.join(os.path.dirname(__file__), "businesses")

T = TypeVar("T", bound=BaseModel)


def _biz_dir(business_id: str) -> str:
    return os.path.join(_STORE_DIR, business_id)


def _path(business_id: str, name: str) -> str:
    return os.path.join(_biz_dir(business_id), f"{name}.json")


def _load(business_id: str, name: str, model: Type[T]) -> list[T]:
    path = _path(business_id, name)
    if not os.path.isfile(path):
        return []
    try:
        with open(path, encoding="utf-8") as fh:
            raw = json.load(fh)
        return [model.model_validate(r) for r in raw]
    except Exception:
        return []


def _save(business_id: str, name: str, records: list[BaseModel]) -> str:
    os.makedirs(_biz_dir(business_id), exist_ok=True)
    path = _path(business_id, name)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump([r.model_dump(mode="json") for r in records], fh, indent=2)
    return path


# --- Employees -------------------------------------------------------------

def load_employees(business_id: str) -> list[Employee]:
    return _load(business_id, "employees", Employee)


def save_employees(business_id: str, employees: list[Employee]) -> str:
    return _save(business_id, "employees", employees)


def upsert_employee(business_id: str, employee: Employee) -> list[Employee]:
    employees = load_employees(business_id)
    for i, e in enumerate(employees):
        if e.id == employee.id:
            employees[i] = employee
            break
    else:
        employees.append(employee)
    save_employees(business_id, employees)
    return employees


def delete_employee(business_id: str, employee_id: str) -> list[Employee]:
    employees = [e for e in load_employees(business_id) if e.id != employee_id]
    save_employees(business_id, employees)
    return employees


# --- Shifts ----------------------------------------------------------------

def load_shifts(business_id: str) -> list[Shift]:
    return _load(business_id, "shifts", Shift)


def save_shifts(business_id: str, shifts: list[Shift]) -> str:
    return _save(business_id, "shifts", shifts)


def upsert_shift(business_id: str, shift: Shift) -> list[Shift]:
    shifts = load_shifts(business_id)
    for i, s in enumerate(shifts):
        if s.id == shift.id:
            shifts[i] = shift
            break
    else:
        shifts.append(shift)
    save_shifts(business_id, shifts)
    return shifts


def delete_shift(business_id: str, shift_id: str) -> list[Shift]:
    shifts = [s for s in load_shifts(business_id) if s.id != shift_id]
    save_shifts(business_id, shifts)
    return shifts


# --- Inventory -------------------------------------------------------------

def load_inventory(business_id: str) -> list[InventoryRecord]:
    return _load(business_id, "inventory", InventoryRecord)


def save_inventory(business_id: str, inventory: list[InventoryRecord]) -> str:
    return _save(business_id, "inventory", inventory)


def upsert_inventory_item(business_id: str, item: InventoryRecord) -> list[InventoryRecord]:
    """Inventory is keyed by item name (case-insensitive)."""
    inventory = load_inventory(business_id)
    for i, it in enumerate(inventory):
        if it.name.strip().lower() == item.name.strip().lower():
            inventory[i] = item
            break
    else:
        inventory.append(item)
    save_inventory(business_id, inventory)
    return inventory


def delete_inventory_item(business_id: str, name: str) -> list[InventoryRecord]:
    key = name.strip().lower()
    inventory = [it for it in load_inventory(business_id) if it.name.strip().lower() != key]
    save_inventory(business_id, inventory)
    return inventory
