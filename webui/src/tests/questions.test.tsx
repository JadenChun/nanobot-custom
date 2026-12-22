import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it, vi } from 'vitest'
import { SessionQuestionCard } from '@/components/thread/SessionQuestionCard'

const request = (questions: Array<{
  prompt: string
  options?: Array<{ label: string; description?: string; recommended?: boolean }>
  multiple?: boolean
  allow_custom?: boolean
}>) => ({
  request_id: 'request-1',
  session_key: 'session-1',
  questions,
})

describe('SessionQuestionCard', () => {
  it('renders grouped single-choice questions and submits their option labels in question order', async () => {
    const user = userEvent.setup()
    const onReply = vi.fn().mockResolvedValue(undefined)

    render(
      <SessionQuestionCard
        request={request([
          {
            prompt: 'Choose a style',
            options: [
              { label: 'Concise', description: 'Use fewer words', recommended: true },
              { label: 'Detailed', description: 'Include more context' },
            ],
          },
          {
            prompt: 'Choose a tone',
            options: [{ label: 'Warm' }, { label: 'Formal' }],
          },
        ])}
        onReply={onReply}
      />,
    )

    expect(screen.getByText('Choose a style')).toBeTruthy()
    expect(screen.getByText('Choose a tone')).toBeTruthy()
    expect(screen.getByRole('radio', { name: /Concise/ })).toBeTruthy()
    expect(screen.getByText('Use fewer words')).toBeTruthy()
    expect(screen.getByText('Recommended')).toBeTruthy()

    await user.click(screen.getByRole('button', { name: /submit/i }))
    expect(onReply).not.toHaveBeenCalled()

    await user.click(screen.getByRole('radio', { name: /Concise/ }))
    await user.click(screen.getByRole('radio', { name: /Warm/ }))
    await user.click(screen.getByRole('button', { name: /submit/i }))

    await waitFor(() => expect(onReply).toHaveBeenCalledWith([['Concise'], ['Warm']]))
  })

  it('renders multiple-choice questions as checkboxes and submits selected option labels', async () => {
    const user = userEvent.setup()
    const onReply = vi.fn().mockResolvedValue(undefined)

    render(
      <SessionQuestionCard
        request={request([
          {
            prompt: 'Select topics',
            multiple: true,
            options: [{ label: 'Planning' }, { label: 'Coding' }, { label: 'Writing' }],
          },
        ])}
        onReply={onReply}
      />,
    )

    const planning = screen.getByRole('checkbox', { name: /Planning/ })
    const coding = screen.getByRole('checkbox', { name: /Coding/ })
    expect(screen.getByRole('checkbox', { name: /Writing/ })).toBeTruthy()

    await user.click(planning)
    await user.click(coding)
    await user.click(screen.getByRole('button', { name: /submit/i }))

    await waitFor(() => expect(onReply).toHaveBeenCalledWith([['Planning', 'Coding']]))
  })

  it('provides text input for questions without options and for questions that allow custom input', async () => {
    const user = userEvent.setup()
    const onReply = vi.fn().mockResolvedValue(undefined)

    render(
      <SessionQuestionCard
        request={request([
          { prompt: 'What should we call it?' },
          {
            prompt: 'Select a topic or add one',
            allow_custom: true,
            options: [{ label: 'Planning' }],
          },
        ])}
        onReply={onReply}
      />
    )

    const textInputs = screen.getAllByRole('textbox')
    expect(textInputs).toHaveLength(2)
    const nameInput = textInputs[0]
    await user.type(nameInput, 'Project Aurora')
    await user.click(screen.getByRole('radio', { name: /Planning/ }))
    await user.click(screen.getByRole('button', { name: /submit/i }))

    await waitFor(() => expect(onReply).toHaveBeenCalledWith([['Project Aurora'], ['Planning']]))
  })

  it('sends null on Cancel', async () => {
    const user = userEvent.setup()
    const onReply = vi.fn().mockResolvedValue(undefined)

    render(
      <SessionQuestionCard
        request={request([{ prompt: 'Choose a style', options: [{ label: 'Concise' }] }])}
        onReply={onReply}
      />,
    )

    await user.click(screen.getByRole('button', { name: /cancel/i }))

    await waitFor(() => expect(onReply).toHaveBeenCalledWith(null))
  })

  it('keeps selections after a failed reply so the user can retry', async () => {
    const user = userEvent.setup()
    const onReply = vi.fn()
      .mockRejectedValueOnce(new Error('Temporary failure'))
      .mockResolvedValueOnce(undefined)

    render(
      <SessionQuestionCard
        request={request([{ prompt: 'Choose a style', options: [{ label: 'Concise' }] }])}
        onReply={onReply}
      />,
    )

    const concise = screen.getByRole('radio', { name: /Concise/ })
    await user.click(concise)
    await user.click(screen.getByRole('button', { name: /submit/i }))

    await waitFor(() => expect(onReply).toHaveBeenCalledTimes(1))
    expect((concise as HTMLInputElement).checked).toBe(true)

    await user.click(screen.getByRole('button', { name: /submit/i }))

    await waitFor(() => expect(onReply).toHaveBeenCalledTimes(2))
    expect(onReply).toHaveBeenNthCalledWith(1, [['Concise']])
    expect(onReply).toHaveBeenNthCalledWith(2, [['Concise']])
  })
})
