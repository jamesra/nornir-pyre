"""
Created on Apr 10, 2013

@author: u0388504
"""

import logging

from pyre.interfaces.managers.command_history import ICommandHistory

_logger = logging.getLogger(__name__)


class CommandHistory(ICommandHistory):
    """Saves and returns objects along with indices"""

    @property
    def HistoryDepth(self):
        return len(self.History)

    def __init__(self):
        self.History = []
        self.HistoryIndex = 0

    def SaveState(self, recoveryfunc, *args, **kwargs):
        """Copy the transform points into the undo history.
           Data is the data to pass to the recovery function"""

        if args is None:
            args = []
        if kwargs is None:
            kwargs = {}

        assert (isinstance(kwargs, dict))

        if self.HistoryIndex > 0:
            del self.History[0:self.HistoryIndex]
            self.HistoryIndex = 0

        self.History.insert(0, (recoveryfunc, args, kwargs))

        # PROVISIONAL: undo depth of 15 dates from the 2013 initial check-in (f089eb9) with no recorded
        # reason; the memory of the largest undo entry (a full point-array snapshot) would settle it.
        if len(self.History) > 15:
            del self.History[-1]

    def Undo(self):
        """Restore the state saved before the newest change not yet undone; each press goes one step back.

        History[0] is the newest entry, and each entry holds the state from before its change.
        HistoryIndex counts the entries already undone.
        """
        if self.HistoryIndex >= len(self.History):
            _logger.info("Nothing left to undo (%d entries)", len(self.History))
            return
        self.RestoreState(self.HistoryIndex)
        self.HistoryIndex += 1

    def Redo(self):
        """Reapply the most recently undone change, when its result is in the history.

        The state after change k is the state saved before change k-1, i.e. History[k-1]. The newest
        change's result is not saved anywhere, so it cannot be redone.
        """
        if self.HistoryIndex < 2:
            _logger.info("Nothing to redo")
            return
        self.HistoryIndex -= 1
        self.RestoreState(self.HistoryIndex - 1)

    def RestoreState(self, index=None):
        """Replace current points with points from undo history"""

        if len(self.History) <= 0:
            return

        if index is None:
            index = 0

        if index < 0:
            index = 0
        if index >= len(self.History):
            index = len(self.History) - 1

        _logger.info("Restore state #%d", index)

        (recoveryfunction, args, kwargs) = self.History[index]

        recoveryfunction(*args, **kwargs)
