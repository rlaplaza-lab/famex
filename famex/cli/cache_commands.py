"""Cache management commands for FAMEX CLI."""

from __future__ import annotations

from typing import Any

import click

from famex.backends.cache import BYTES_PER_MB, get_model_cache
from famex.utils.logging import MARK_FAIL, MARK_OK, SEPARATOR_LINE


@click.group(help="Manage FAMEX model cache")
def cache() -> None:
    """Manage FAMEX model cache."""


@cache.command(help="Show cache information")
def info() -> None:
    """Show information about cached models."""
    model_cache = get_model_cache()
    cache_info = model_cache.get_cache_info()

    cache_dir = cache_info.get("cache_dir", str(getattr(model_cache, "cache_dir", "")))
    model_count = cache_info.get("model_count", 0)
    raw_total_mb = cache_info.get("total_size_mb", 0.0)
    total_size_mb = (
        float(raw_total_mb)
        if isinstance(raw_total_mb, int | float) and not isinstance(raw_total_mb, bool)
        else 0.0
    )
    models = cache_info.get("models") or []

    click.echo("FAMEX Model Cache Information")
    click.echo(SEPARATOR_LINE)
    click.echo(f"Cache directory: {cache_dir}")
    click.echo(f"Number of models: {model_count}")
    click.echo(f"Total size: {total_size_mb:.2f} MB")
    click.echo()

    if models:
        click.echo("Cached models:")
        for model in models:
            if not isinstance(model, dict):
                click.echo("  - <invalid metadata entry>")
                continue
            model_name = model.get("model_name") or model.get("filename") or "<unknown>"
            raw_size = model.get("size", 0)
            size_bytes = (
                float(raw_size)
                if isinstance(raw_size, int | float) and not isinstance(raw_size, bool)
                else 0.0
            )
            click.echo(f"  - {model_name} ({size_bytes / BYTES_PER_MB:.2f} MB)")
    else:
        click.echo("No models cached.")


@cache.command(help="Clear model cache")
@click.option("--model", help="Specific model to clear (optional)")
@click.option("--yes", is_flag=True, help="Skip confirmation prompt")
def clear(model: str | None, yes: bool) -> None:
    """Clear model cache."""
    model_cache = get_model_cache()
    prompt = f"Clear cache for model '{model}'?" if model else "Clear entire model cache?"

    if not yes and not click.confirm(prompt):
        click.echo("Cancelled.")
        return

    removed = model_cache.clear_cache(model_name=model)
    if model:
        if removed == 0:
            click.echo(f"No cached entries found for model '{model}'.")
        else:
            noun = "entry" if removed == 1 else "entries"
            click.echo(f"Cleared cache for model '{model}' ({removed} {noun}).")
    else:
        click.echo("Cleared entire model cache.")


@cache.command(help="Verify cache integrity")
@click.pass_context
def verify(ctx: click.Context) -> None:
    """Verify integrity of cached models."""
    model_cache = get_model_cache()
    entries: list[Any] = model_cache.verify_entries()

    click.echo("Verifying cache integrity...")

    verified = 0
    corrupted = 0

    for entry in entries:
        if not isinstance(entry, dict):
            click.echo(f"  {MARK_FAIL} <unknown> (invalid metadata entry)")
            corrupted += 1
            continue
        model_name = (
            entry.get("model_name")
            or entry.get("filename")
            or entry.get("model_hash")
            or "<unknown>"
        )
        if entry.get("valid"):
            click.echo(f"  {MARK_OK} {model_name}")
            verified += 1
        else:
            reason = entry.get("reason") or entry.get("status") or "corrupted"
            click.echo(f"  {MARK_FAIL} {model_name} ({reason})")
            corrupted += 1

    click.echo()
    click.echo(f"Verified: {verified}, Corrupted: {corrupted}")

    if corrupted > 0:
        click.echo("Run 'famex cache clear' to remove corrupted entries.")
        ctx.exit(1)


if __name__ == "__main__":
    cache()
