# Bounty Brands RMA Ops Dashboard Guide

## 1) Dashboard flow at a glance

### App start / landing (Consolidated View)
1. App initializes session state, filters, caches, and sync flags.
2. Consolidated view auto-loads all 5 stores if cache is empty.
3. Each store fetch is logged as an activity entry.
4. While all-store sync is running:
   - action controls are disabled;
   - a loading panel appears with an estimated countdown;
   - consolidated table is hidden until sync completion.
5. On completion:
   - current activity is set to idle;
   - consolidated table becomes visible;
   - activity stream and sidebar log both retain sync entries.

## 2) Buttons and what each click does

## Consolidated controls
- **Refresh All Stores**
  - Runs a full reload for every configured store.
  - Clears enriched store datasets so they can be rebuilt from fresh base data.
  - Updates `last_sync_time`.
  - Writes start/progress/completion activity rows.

- **Sync All Updates**
  - Runs incremental sync across all stores.
  - Fetches only updates since each store’s last sync timestamp.
  - Writes start/progress/completion activity rows.

- **Clear consolidated filters**
  - Resets consolidated status/store filters to default (“All”).

## Store-level controls (per selected store)
- **Full Refresh** (sidebar)
  - Reloads full base RMA data for selected store and resets enriched cache.
- **Sync Updates** (sidebar)
  - Performs incremental update merge for selected store.
- **Force Courier Refresh** (sidebar)
  - Re-checks tracking/courier statuses for loaded RMAs.
- **Refresh [Store]** (main table section)
  - Clears loaded table data for active store and reruns page.
- **Clear All Filters / Clear / ✕ Clear**
  - Resets active filter selections in command centre.

## 3) Sync/update points and timing

- **Auto bootstrap sync (Consolidated):**
  - Trigger: initial load if no per-store cached data exists.
  - Scope: all five stores.
  - UI state: controls disabled + loading card + ETA.

- **Manual all-store full refresh:**
  - Trigger: “Refresh All Stores”.
  - Scope: full store reloads.

- **Manual all-store incremental sync:**
  - Trigger: “Sync All Updates”.
  - Scope: delta updates since last sync timestamps.

- **Store-level full refresh / incremental sync:**
  - Trigger: sidebar actions for active store.
  - Scope: current store only.

## 4) Activity visibility (live and historical)

- **Live activity stream (main page):**
  - Appears directly under the connection status line.
  - Shows newest activity first in row format.

- **Sidebar activity log:**
  - Same row-style log format with one event per row.
  - Useful for persistent visibility while navigating stores/workspaces.

## 5) Why loading + disabled controls matter

When all stores are loading/syncing, partial datasets can cause confusing UI states (e.g., empty/partial tables or double-clicked actions). The loading state prevents accidental button presses and clearly communicates:
- that sync is still active,
- what stage is running,
- and when completion is expected (ETA countdown).

## 6) Data table availability rule

- Consolidated table should appear **after** all-store sync is complete.
- During all-store sync, a temporary message explains table suppression.

## 7) Operational recommendations

- Use **Refresh All Stores** at start-of-shift.
- Use **Sync All Updates** during day for quicker deltas.
- Monitor activity stream for any store that lags behind expected completion.
- Use store-level controls for isolated troubleshooting rather than full global refresh.
