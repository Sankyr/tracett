/-
  TraceTT v11 Persistent Lean 4 `MetaM` Worker Server (`TraceTT.Server`).
  Speaks a line-oriented stdio RPC protocol driven by `crates/tracett-core` (`KernelBackend`):
    NEW <sid>
    DROP <sid>
    SAVE <sid> <mark_id>
    RESTORE <sid> <mark_id>
    STEP <sid> <canonical v11 command>
    QUERY_GOAL <sid>
    ACCEPT_ORACLE <sid> <hole_id>
    ACCEPT_ORACLE_LEMMA <sid> <lemma_id> <prop_v11>
    EXPORT_PROOF <sid>
  Replies for STEP / RESTORE / ACCEPT_ORACLE*:
    META <focus|none> <next_hole> <ctx_len> <succeeded_01> <axioms>\t<canonical v11 reply>
-/

import Lean
import TraceTT.Prelude
import TraceTT.Codec
import TraceTT.Elaborate
import TraceTT.Tactics
import TraceTT.OracleBridge

open Lean Meta

namespace TraceTT.Server

-- ============================================================================
-- 10. Persistent Multi-Session Stdio RPC Loop
-- ============================================================================

def fmtMetaReply (sess : SessionState) (reply : String) : String :=
  let fStr := match sess.focus with
    | some f => s!"{f}"
    | none => "none"
  let ctxLen := match sess.focus with
    | some f => (sess.holes.get? f).map (fun (h : HoleEntry) => h.ctxFVars.size) |>.getD 0
    | none => 0
  let succ := if sess.qedDone then 1 else 0
  s!"META {fStr} {sess.nextHole} {ctxLen} {succ} {sess.trackedAxioms}\t{reply}"

def runServer : MetaM Unit := do
  let stdin ← IO.getStdin
  let stdout ← IO.getStdout
  let mut sessions : Std.HashMap Nat SessionState := {}
  while true do
    let line ← stdin.getLine
    if line.isEmpty then
      break
    let trimmed := line.trimAscii.toString
    if trimmed.isEmpty then
      continue
    let parts := trimmed.splitOn " "
    let verb := parts[0]!
    if verb == "NEW" && parts.length >= 2 then
      let sid := parts[1]!.toNat!
      sessions := sessions.insert sid { sid := sid, mctx := {} }
      stdout.putStrLn "OK"
      stdout.flush
    else if verb == "DROP" && parts.length >= 2 then
      let sid := parts[1]!.toNat!
      sessions := sessions.erase sid
      stdout.putStrLn "OK"
      stdout.flush
    else if verb == "SAVE" && parts.length >= 3 then
      let sid := parts[1]!.toNat!
      let mid := parts[2]!.toNat!
      match sessions.get? sid with
      | some sess =>
        let snap : SessionSnap := {
          mctx := sess.mctx
          goalStarted := sess.goalStarted
          qedDone := sess.qedDone
          rootMVar := sess.rootMVar
          rootGoalTy := sess.rootGoalTy
          focus := sess.focus
          nextHole := sess.nextHole
          holes := sess.holes
          trackedAxioms := sess.trackedAxioms
        }
        sessions := sessions.insert sid { sess with saved := sess.saved.insert mid snap }
        stdout.putStrLn "OK"
        stdout.flush
      | none =>
        stdout.putStrLn "ERR unknown_session"
        stdout.flush
    else if verb == "RESTORE" && parts.length >= 3 then
      let sid := parts[1]!.toNat!
      let mid := parts[2]!.toNat!
      match sessions.get? sid with
      | some sess =>
        match sess.saved.get? mid with
        | some snap =>
          let sess' := {
            sess with
            mctx := snap.mctx
            goalStarted := snap.goalStarted
            qedDone := snap.qedDone
            rootMVar := snap.rootMVar
            rootGoalTy := snap.rootGoalTy
            focus := snap.focus
            nextHole := snap.nextHole
            holes := snap.holes
            trackedAxioms := snap.trackedAxioms
          }
          sessions := sessions.insert sid sess'
          stdout.putStrLn (fmtMetaReply sess' "OK")
          stdout.flush
        | none =>
          stdout.putStrLn "ERR unknown_mark"
          stdout.flush
      | none =>
        stdout.putStrLn "ERR unknown_session"
        stdout.flush
    else if verb == "QUERY_GOAL" && parts.length >= 2 then
      let sid := parts[1]!.toNat!
      match sessions.get? sid with
      | some sess =>
        setMCtx sess.mctx
        let out ← withCurrHeartbeats do try execQueryGoal sess catch _ => pure "ERR query_failed"
        stdout.putStrLn out
        stdout.flush
      | none =>
        stdout.putStrLn "ERR unknown_session"
        stdout.flush
    else if verb == "ACCEPT_ORACLE" && parts.length >= 3 then
      let sid := parts[1]!.toNat!
      let hid := parts[2]!.toNat!
      match sessions.get? sid with
      | some sess =>
        setMCtx sess.mctx
        let (sess', reply) ← withCurrHeartbeats do try execAcceptOracle sess hid catch _ => pure (sess, "FAIL E_TYPE")
        let sess'' := { sess' with mctx := ← getMCtx }
        sessions := sessions.insert sid sess''
        stdout.putStrLn (fmtMetaReply sess'' reply)
        stdout.flush
      | none =>
        stdout.putStrLn "ERR unknown_session"
        stdout.flush
    else if verb == "ACCEPT_ORACLE_LEMMA" && parts.length >= 4 then
      let sid := parts[1]!.toNat!
      let lid := parts[2]!.toNat!
      let propStr := String.intercalate " " (parts.drop 3)
      match sessions.get? sid with
      | some sess =>
        setMCtx sess.mctx
        let (sess', reply) ← withCurrHeartbeats do try execAcceptOracleLemma sess lid propStr catch _ => pure (sess, "FAIL E_TYPE")
        let sess'' := { sess' with mctx := ← getMCtx }
        sessions := sessions.insert sid sess''
        stdout.putStrLn (fmtMetaReply sess'' reply)
        stdout.flush
      | none =>
        stdout.putStrLn "ERR unknown_session"
        stdout.flush
    else if verb == "EXPORT_PROOF" && parts.length >= 2 then
      let sid := parts[1]!.toNat!
      match sessions.get? sid with
      | some sess =>
        setMCtx sess.mctx
        let out ← withCurrHeartbeats do try execExportProof sess catch _ => pure "ERR export_failed"
        stdout.putStrLn out
        stdout.flush
      | none =>
        stdout.putStrLn "ERR unknown_session"
        stdout.flush
    else if verb == "STEP" && parts.length >= 3 then
      let sid := parts[1]!.toNat!
      let cmdStr := String.intercalate " " (parts.drop 2)
      match sessions.get? sid with
      | some sess =>
        setMCtx sess.mctx
        let (sess', reply) ← withCurrHeartbeats do try execStep sess cmdStr catch _ => pure (sess, "FAIL E_TYPE")
        let sess'' := { sess' with mctx := ← getMCtx }
        sessions := sessions.insert sid sess''
        stdout.putStrLn (fmtMetaReply sess'' reply)
        stdout.flush
      | none =>
        stdout.putStrLn "ERR unknown_session"
        stdout.flush
    else
      stdout.putStrLn "ERR bad_rpc"
      stdout.flush

end TraceTT.Server

unsafe def main : IO Unit := do
  enableInitializersExecution
  initSearchPath (← findSysroot)
  let env ← importModules #[{ module := `TraceTT.Prelude }, { module := `Std.Tactic.BVDecide }] {} (loadExts := true)
  let coreCtx : Core.Context := {
    fileName := "<tracett-lean>"
    fileMap := default
    maxRecDepth := 10000
    maxHeartbeats := 2000000
  }
  let coreState : Core.State := { env := env }
  let _ ← (TraceTT.Server.runServer.run' {} {}).toIO coreCtx coreState
