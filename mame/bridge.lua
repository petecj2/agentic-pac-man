-- bridge.lua -- the MAME-side half of the agentic-pac-man bridge.
--
-- Launched by launcher.py as:
--     mame pacman -autoboot_script mame/bridge.lua
--
-- Connects back to the Python server (already listening) and exchanges
-- newline-delimited JSON: one state packet out, one action packet in. Python
-- decides; this script only does I/O.
--
-- STRUCTURE: a straight-line coroutine main loop, not frame callbacks.
--
-- An -autoboot_script runs inside a coroutine, so it can yield with emu.wait*.
-- The loop is therefore simply:
--
--     emu.wait_next_frame()   -- exactly one emulated frame elapses
--     send state; emu.pause()
--     repeat emu.wait_next_update() until an action arrives
--     apply it; emu.unpause()
--
-- The obvious alternative - do this inside emu.add_machine_frame_notifier - is
-- BROKEN, and was measured to be broken on MAME 0.289 before this was written.
-- The frame notifier keeps firing while the machine is paused (120 updates while
-- paused produced 120 notifications and zero change in work RAM), so a notifier
-- that pauses on every call re-pauses before the CPU can run: the frame counter
-- races ahead while emulation sits frozen on Pac-Man's boot self-test pattern.
-- Pausing is only safe from a context that yields, which is this one.
--
-- Measured on 0.289: 60 x emu.wait_next_frame() advances emulated time by
-- 0.99 s, i.e. one call really is one frame at 60 Hz.
--
-- MAME's Lua API has been reshaped across releases, so everything
-- version-sensitive is feature-detected below and fails loudly: silently
-- misreading memory would be far worse than refusing to start.

local HOST        = os.getenv("PACMAN_BRIDGE_HOST") or "127.0.0.1"
local PORT        = tonumber(os.getenv("PACMAN_BRIDGE_PORT") or "8900")
local MECHANISM   = os.getenv("PACMAN_BRIDGE_MECHANISM") or "pause"
local FRAME_SKIP  = math.max(1, tonumber(os.getenv("PACMAN_BRIDGE_FRAME_SKIP") or "1"))
local PROTOCOL    = 1

-- Frames to hold a pulsed input (coin, start) before releasing. The hardware
-- edge-triggers these, so holding one forever reads as a stuck switch.
local PULSE_FRAMES = 3

-- In `pause` mechanism only: how long to wait non-yielding before pausing and
-- yielding so the window keeps redrawing. Well above a local round trip, so the
-- fast path never pauses.
local PAUSE_AFTER_S = tonumber(os.getenv("PACMAN_BRIDGE_PAUSE_AFTER") or "0.1")

-- Hard ceiling on one wait. A non-yielding loop with a dead peer would wedge
-- MAME into a window the user cannot close, so this is a safety valve.
--
-- 300s, not 60: an LLM agent that reasons over the board legitimately takes 30-60s
-- per decision, and a guard meant to catch a *dead* peer must not fire on a merely
-- slow one. At 60 it aborted games on the second decision.
local WAIT_TIMEOUT_S = tonumber(os.getenv("PACMAN_BRIDGE_WAIT_TIMEOUT") or "300")

-- ---------------------------------------------------------------------------
-- Minimal JSON. Hand-rolled on purpose: MAME bundles a json module for its
-- plugins, but an -autoboot_script does not reliably get the plugin search
-- path, and a silent require() failure here would be a miserable thing to
-- debug. We control both ends of this wire, so the subset is enough.
-- ---------------------------------------------------------------------------

local function esc(s)
  s = s:gsub('[%c"\\]', function(c)
    if     c == '"'  then return '\\"'
    elseif c == '\\' then return '\\\\'
    elseif c == '\n' then return '\\n'
    elseif c == '\r' then return '\\r'
    elseif c == '\t' then return '\\t'
    else return string.format('\\u%04x', c:byte()) end
  end)
  return s
end

local encode  -- forward declaration; encode_value recurses through it

local function encode_value(v)
  local t = type(v)
  if t == "nil"     then return "null"
  elseif t == "boolean" then return v and "true" or "false"
  elseif t == "number"  then
    -- Integers must not acquire a ".0": the Python side reads some of these as
    -- dict keys, where 16 and 16.0 are different keys.
    if v == math.floor(v) and math.abs(v) < 2^53 then return string.format("%d", v) end
    return string.format("%.17g", v)
  elseif t == "string"  then return '"' .. esc(v) .. '"'
  elseif t == "table"   then return encode(v)
  else error("cannot encode a " .. t) end
end

--- Encode a table. Arrays (t[1] present or empty) become [...]; else {...}.
encode = function(t)
  if #t > 0 or next(t) == nil then
    local parts = {}
    for i = 1, #t do parts[i] = encode_value(t[i]) end
    return "[" .. table.concat(parts, ",") .. "]"
  end
  local parts, n = {}, 0
  for k, v in pairs(t) do
    n = n + 1
    parts[n] = '"' .. esc(tostring(k)) .. '":' .. encode_value(v)
  end
  return "{" .. table.concat(parts, ",") .. "}"
end

--- Decode one *flat* JSON object: string/number/bool/null values, plus arrays
--- of numbers (for the READ request's address list). That is the whole set of
--- shapes Python sends; anything else is a protocol bug worth shouting about.
local function decode_flat(s)
  local obj = {}
  -- Arrays first, so the scalar pass below cannot mangle their contents.
  for key, body in s:gmatch('"([^"]+)"%s*:%s*%[([^%]]*)%]') do
    local arr = {}
    for num in body:gmatch("[-%w%.xX]+") do arr[#arr + 1] = tonumber(num) end
    obj[key] = arr
  end
  for key, raw in s:gmatch('"([^"]+)"%s*:%s*([^,{}%[%]]+)') do
    raw = raw:gsub("^%s+", ""):gsub("%s+$", "")
    if raw:sub(1, 1) == '"' then
      obj[key] = raw:sub(2, -2)
    elseif raw == "true" then obj[key] = true
    elseif raw == "false" then obj[key] = false
    elseif raw == "null" then obj[key] = nil
    else obj[key] = tonumber(raw) or raw end
  end
  return obj
end

-- ---------------------------------------------------------------------------
-- MAME API compatibility shims
-- ---------------------------------------------------------------------------

local api = {}  -- records which variant we bound, reported in the hello packet

--- manager.machine (modern) or manager:machine() (older).
local function get_machine()
  if manager.machine then api.machine = "manager.machine"; return manager.machine end
  if manager.machine_get or type(manager) == "table" then
    local ok, m = pcall(function() return manager:machine() end)
    if ok and m then api.machine = "manager:machine()"; return m end
  end
  error("bridge.lua: cannot reach the machine object through this MAME's Lua API")
end

local machine = get_machine()

--- Yield until one more emulated frame has completed.
local function wait_next_frame()
  if emu.wait_next_frame then
    api.wait_frame = "emu.wait_next_frame"
    return emu.wait_next_frame
  end
  error(
    "bridge.lua: this MAME has no emu.wait_next_frame(). The bridge needs a " ..
    "yielding wait, because pausing from a frame notifier does not stop the " ..
    "CPU (see the comment at the top of this file). MAME 0.289 or newer is " ..
    "required."
  )
end

--- Yield until the next UI update. Keeps firing while the machine is paused,
--- which is what lets us poll the socket without advancing emulation.
local function wait_next_update()
  if emu.wait_next_update then
    api.wait_update = "emu.wait_next_update"
    return emu.wait_next_update
  elseif emu.wait then
    api.wait_update = "emu.wait(0)"
    return function() emu.wait(0) end
  end
  error("bridge.lua: this MAME has no emu.wait_next_update() or emu.wait()")
end

local next_frame = wait_next_frame()
local next_update = wait_next_update()

--- Resolve the pause/unpause pair. Returns two functions, or nil if this build
--- offers no way to pause (in which case the caller falls back to spin mode).
---
--- Verified on MAME 0.289: pause lives on the `emu` table as emu.pause() and
--- emu.unpause(), NOT as methods on the machine object - `machine:pause()` is
--- nil there. `machine.paused` is a read-only boolean property, which is what
--- the state packet reports. The machine-method branch is kept for builds that
--- expose it, but emu.* is tried first because it is what actually exists.
local function detect_pause()
  if type(emu.pause) == "function" and type(emu.unpause) == "function" then
    api.pause = "emu.pause/emu.unpause"
    return function() emu.pause() end, function() emu.unpause() end
  end
  local ok, method = pcall(function() return machine.pause end)
  if ok and type(method) == "function" then
    api.pause = "machine:pause/machine:resume"
    return function() machine:pause() end, function() machine:resume() end
  end
  api.pause = "none"
  return nil, nil
end

local pause_emu, unpause_emu = detect_pause()

local function mame_version()
  if emu.app_version then
    local ok, v = pcall(emu.app_version)
    if ok and v then return tostring(v) end
    if type(emu.app_version) == "string" then return emu.app_version end
  end
  return "unknown"
end

--- The Z80 program address space, where Pac-Man's RAM lives.
local function get_program_space()
  local dev = machine.devices[":maincpu"]
  if not dev then error("bridge.lua: no :maincpu device; is this really pacman?") end
  local space = dev.spaces["program"]
  if not space then error("bridge.lua: :maincpu has no program space") end
  return space
end

local space = get_program_space()

local function read_u8(addr)
  local ok, v = pcall(function() return space:read_u8(addr) end)
  return ok and v or 0
end

-- ---------------------------------------------------------------------------
-- Input binding
-- ---------------------------------------------------------------------------

-- Candidate MAME ioport field names per logical input, most likely first. Pac-
-- Man's field names have been stable, but cabinet type and driver revisions
-- shift them, so each is resolved by search and the result is reported in the
-- hello packet. A missing binding shows up there rather than as a Pac-Man that
-- mysteriously will not turn.
local INPUT_CANDIDATES = {
  UP    = { "P1 Up", "P1 Joystick Up", "1 Player Up", "Up" },
  DOWN  = { "P1 Down", "P1 Joystick Down", "1 Player Down", "Down" },
  LEFT  = { "P1 Left", "P1 Joystick Left", "1 Player Left", "Left" },
  RIGHT = { "P1 Right", "P1 Joystick Right", "1 Player Right", "Right" },
  COIN  = { "Coin 1", "Coin A", "Coin" },
  START = { "1 Player Start", "Start 1", "P1 Start", "1 Player Start / Button 1" },
}

local fields = {}      -- logical name -> ioport_field
local field_names = {} -- logical name -> the MAME name we bound (for hello)
local all_fields = {}  -- lowercased MAME name -> ioport_field

local function index_all_fields()
  for port_tag, port in pairs(machine.ioport.ports) do
    for field_name, f in pairs(port.fields) do
      all_fields[field_name:lower()] = f
      -- Keep a tag-qualified alias too, in case two ports share a field name.
      all_fields[(port_tag .. ":" .. field_name):lower()] = f
    end
  end
end

local function bind_inputs()
  index_all_fields()
  for logical, candidates in pairs(INPUT_CANDIDATES) do
    field_names[logical] = ""
    for _, name in ipairs(candidates) do
      local f = all_fields[name:lower()]
      if f then
        fields[logical] = f
        field_names[logical] = name
        break
      end
    end
  end
end

bind_inputs()

-- ---------------------------------------------------------------------------
-- RAM addresses. Every one of these is a HYPOTHESIS from community Pac-Man
-- disassemblies and is unverified until tools/ram_probe.py (build step 4)
-- confirms it against what is on screen. They are read and shipped raw; Python
-- does the decoding, so a wrong guess here is a one-line fix there.
-- ---------------------------------------------------------------------------

-- Defaults match memory_map.py as established by build step 4 on MAME 0.289 /
-- puckman. PACMAN_BRIDGE_WATCH overrides them, so memory_map.py stays the single
-- source of truth and a corrected address does not have to be edited twice.
local WATCH = {
  score0 = 0x4E80,  -- score, 3-byte BCD, least significant first
  score1 = 0x4E81,
  score2 = 0x4E82,
  lives  = 0x4E00,  -- verified: reads 3 at game start, counts down
  pac_y  = 0x4D08,  -- chosen: screen-oriented copy (y falls as Pac-Man rises)
  pac_x  = 0x4D09,
}

-- "name:hexaddr,name:hexaddr,..." from launcher.py.
local watch_env = os.getenv("PACMAN_BRIDGE_WATCH")
if watch_env and #watch_env > 0 then
  local parsed, count = {}, 0
  for name, addr in watch_env:gmatch("([%w_]+):([%x]+)") do
    parsed[name] = tonumber(addr, 16)
    count = count + 1
  end
  if count > 0 then WATCH = parsed end
end

local function read_watch()
  local raw = {}
  for name, addr in pairs(WATCH) do raw[name] = read_u8(addr) end
  return raw
end

-- ---------------------------------------------------------------------------
-- Socket
-- ---------------------------------------------------------------------------

local sock = emu.file("rw")
local rx = ""   -- inbound byte buffer; packets are newline-delimited

local function sock_open()
  local target = string.format("socket.%s:%d", HOST, PORT)
  local err = sock:open(target)
  -- MAME has returned both an integer (0 == success, which is TRUTHY in Lua)
  -- and a std::error_condition (falsy on success) here across versions, so
  -- test for both rather than trusting truthiness.
  if err ~= nil and err ~= 0 then
    error(string.format("bridge.lua: cannot connect to %s (%s)", target, tostring(err)))
  end
end

sock_open()

--- Write one packet. Failures are swallowed deliberately: Python hangs up
--- immediately after sending `quit`, so the farewell `bye` routinely races a
--- closed socket, and a raised error inside a frame callback would take MAME
--- down with it. By that point the session is over and there is nobody to tell.
local function send(tbl)
  pcall(function() sock:write(encode(tbl) .. "\n") end)
end

local function log(level, msg)
  send({ type = "log", level = level, msg = msg })
end

--- Pull whatever is available and return one complete line, or nil.
--- MAME's socket reads do not block: they return "" when nothing has arrived.
--- That non-blocking behaviour is the entire reason for the pause mechanism.
local function try_read_line()
  local nl = rx:find("\n", 1, true)
  if not nl then
    local chunk = sock:read(4096)
    if chunk and #chunk > 0 then rx = rx .. chunk end
    nl = rx:find("\n", 1, true)
    if not nl then return nil end
  end
  local line = rx:sub(1, nl - 1)
  rx = rx:sub(nl + 1)
  return line
end

-- ---------------------------------------------------------------------------
-- Input application
-- ---------------------------------------------------------------------------

local held_dir = "NONE"
local pulse = nil          -- { input = "COIN", until_frame = N }
local frame_count = 0

local function apply_inputs()
  for _, dir in ipairs({ "UP", "DOWN", "LEFT", "RIGHT" }) do
    local f = fields[dir]
    if f then f:set_value(dir == held_dir and 1 or 0) end
  end
  for _, name in ipairs({ "COIN", "START" }) do
    local f = fields[name]
    if f then
      local on = pulse ~= nil and pulse.input == name and frame_count < pulse.until_frame
      f:set_value(on and 1 or 0)
    end
  end
  if pulse and frame_count >= pulse.until_frame then pulse = nil end
end

--- Act on one decoded action packet. Returns false if Python asked us to quit.
local function apply_action(act)
  local kind = act.type
  if kind == "quit" then
    send({ type = "bye", reason = "quit requested" })
    return false
  elseif kind == "read" then
    if act.lo and act.hi then
      -- Range form: a hex blob, because the probe samples 1 KB of work RAM many
      -- times per run and an object with a thousand numeric keys is ~10x larger.
      local bytes = {}
      for addr = act.lo, act.hi do
        bytes[#bytes + 1] = string.format("%02x", read_u8(addr))
      end
      send({
        type  = "peek",
        frame = frame_count,
        base  = act.lo,
        hex   = table.concat(bytes),
      })
    else
      local values = {}
      for _, addr in ipairs(act.addrs or {}) do values[addr] = read_u8(addr) end
      send({ type = "peek", frame = frame_count, values = values })
    end
    return true, true  -- handled, but still owed an action: keep waiting
  elseif kind == "action" then
    if act.pulse then
      pulse = { input = act.pulse, until_frame = frame_count + PULSE_FRAMES }
    elseif act.dir then
      held_dir = act.dir
    end
    return true
  end
  log("warn", "ignoring unknown action type: " .. tostring(kind))
  return true
end

-- ---------------------------------------------------------------------------
-- Startup handshake
-- ---------------------------------------------------------------------------

local stopped = false

-- `pause` degrades to `block` if there is nothing to pause with. Both freeze
-- emulation correctly; the only loss is window redraws during a long wait.
if MECHANISM == "pause" and pause_emu == nil then
  MECHANISM = "block"
end

send({
  type         = "hello",
  protocol     = PROTOCOL,
  mame_version = mame_version(),
  game         = machine.system and machine.system.name or "unknown",
  mechanism    = MECHANISM,
  inputs       = field_names,
  api          = api,
})

if MECHANISM == "block" and os.getenv("PACMAN_BRIDGE_MECHANISM") == "pause" then
  log("warn", "no pause function in this MAME; falling back to block (window may stop redrawing during long waits)")
end
if MECHANISM == "realtime" then
  log("warn", "realtime mechanism: emulation keeps advancing while Python decides")
end

for logical, bound in pairs(field_names) do
  if bound == "" then
    log("error", "no ioport field bound for " .. logical)
  end
end

-- ---------------------------------------------------------------------------
-- Main loop
-- ---------------------------------------------------------------------------

local function send_state()
  send({
    type     = "state",
    frame    = frame_count,
    raw      = read_watch(),
    held_dir = held_dir,
    paused   = machine.paused and true or false,
  })
end

--- Block until Python answers.
---
--- The mechanism rests on a measured fact: MAME is single-threaded, so while
--- this coroutine runs without yielding, emulation does not advance at all.
--- Measured on 0.289 - a 250 ms non-yielding spin advanced emulated time by
--- 0.000000 s and left work RAM bit-identical. So a plain non-yielding loop
--- already gives us what the design wanted from emu.pause(), for free.
---
--- emu.pause() is deliberately NOT used on the fast path. Pausing and unpausing
--- once per frame leaves the machine effectively paused forever while
--- wait_next_frame() keeps returning on video frames - emulation stops dead
--- while the frame counter races, which looks like success and is not. That bug
--- is what this structure exists to avoid.
---
--- The only thing a non-yielding wait costs is window redraws, which matters
--- only once waits get long (Phase 2 inference). The "pause" mechanism handles
--- that by pausing and yielding, but only after PAUSE_AFTER_S, so it is never
--- cycled per-frame.
local function await_action()
  -- os.time(), NOT os.clock(). os.clock() returns CPU time consumed by the
  -- process, and under `block` this loop is a deliberate tight non-yielding spin
  -- across MAME's threads, so CPU time runs *ahead* of wall clock - measured at
  -- roughly 3x. A 60s "seconds" guard therefore fired after ~20s of real waiting
  -- and aborted every game on its second slow decision. In `realtime` the loop
  -- yields and burns almost no CPU, which is why this never showed until the first
  -- agent slow enough to need lockstep.
  --
  -- Integer-second granularity is fine for a guard measured in minutes.
  local started = os.time()
  local paused = false

  while not stopped do
    local line = try_read_line()
    if line then
      local act = decode_flat(line)
      local ok, keep_waiting = apply_action(act)
      if not ok then
        stopped = true
        break
      end
      -- A READ is answered inline and does not count as the action we are owed.
      if not keep_waiting then break end
    else
      local waited = os.time() - started

      -- Guard against a dead peer. A non-yielding loop would otherwise wedge
      -- MAME into something the user cannot even close.
      if waited > WAIT_TIMEOUT_S then
        log("error", string.format(
          "no action from Python within %.0fs; shutting the bridge down", WAIT_TIMEOUT_S))
        stopped = true
        break
      end

      if MECHANISM == "realtime" then
        -- Yield without pausing: emulation keeps running while Python decides.
        next_update()
      elseif MECHANISM == "pause" and waited > PAUSE_AFTER_S then
        if not paused then
          pause_emu()
          paused = true
        end
        next_update()
      end
      -- Otherwise: tight loop, no yield. Emulation stays frozen.
    end
  end

  if paused then unpause_emu() end
end

local function exchange()
  send_state()
  await_action()
end

while not stopped do
  next_frame()
  frame_count = frame_count + 1
  if frame_count % FRAME_SKIP == 0 then
    exchange()
  end
  -- Applied after the action lands so the direction is in place for the frame
  -- that next_frame() is about to emulate.
  apply_inputs()
end

pcall(function() sock:close() end)
machine:exit()
